"""
The graph's nodes. Each guard of the hand-built loop (shopdesk/agent/loop.py) lives in exactly one node:

    prepare   the forged-note guard, the refund-intent check, pruning, compaction, the system prompt, a new request id
    agent     the model call with its retries, token and cost counting, the garbled-reply guard, the step and cost caps
    tools     loop detection, the per-message write limit, the permission gate, running each tool, recording facts,
              labelling suspicious text, truncating long results
    finish    the closing trace event

The model, the tools and the cost estimator are looked up on the `loop` module when they are used (loop.chat, loop.run_tool,
loop.estimate_cost), so a test that replaces them there replaces them for the loop AND for the graph.
"""
import dataclasses
import json
import secrets
import time
from types import SimpleNamespace

from langgraph.types import interrupt

from shopdesk.agent import loop
from shopdesk.agent.context import (NOTE_PREFIX, SessionState, compact_old_turns, estimate_tokens, prune_tool_results,
                                    truncate_tool_content)
from shopdesk.agent.guard import SAFE_REPLY, looks_garbled
from shopdesk.agent.prompts import build_system_prompt
from shopdesk.policy import APPROVAL_LIMIT_CENTS
from shopdesk.agent.security import (WRITE_LIMITS, customer_words, find_injection, has_refund_intent, label_for_the_model,
                                     preview_of_suspicious_text, write_signature)
from shopdesk.graph.state import facts_from_plain, facts_to_plain, plain_messages
from shopdesk.multi import router as routing
from shopdesk.multi.specialists import (SPECIALISTS, TRANSFER_NAME, TransferArgs, menu_specs, specialist_prompt,
                                        transfer_problem)
from shopdesk.tools.common import Session, err, ok
from shopdesk.tools.refunds import _IssueRefundInternal, dollars, issue_refund
from shopdesk.tools.common import parse_args
from shopdesk.tools.registry import CODE_ONLY_FIELDS, tool_specs
from shopdesk.tracing import block_to_dict

BUSY = "Sorry, I couldn't finish that request. A human agent will follow up."


EMPTY_APPROVALS = {"confirmed": [], "declined": [], "staff_approved": [], "staff_declined": []}


def is_a_real_yes(decision, shown) -> bool:
    """
    A yes counts only if it is a real boolean True, says WHAT it is for (the order and the amount shown), says WHICH question it answers
    (a customer's confirmation cannot be replayed as a staff approval), and, for a staff approval, comes from a staff identity.
    """
    if not isinstance(decision, dict) or decision.get("approved") is not True:
        return False
    if decision.get("for") != shown["for"] or decision.get("kind") != shown["kind"]:
        return False
    if shown["kind"] == "staff_approval":
        by = decision.get("by")
        return isinstance(by, str) and by.startswith("staff:") and len(by) > len("staff:")
    return True


def parsed_refund(args):
    """(order_id, amount_cents) of an issue_refund request, read exactly the way the tool reads it; None if the tool would reject it."""
    clean = {k: v for k, v in (args or {}).items() if k not in CODE_ONLY_FIELDS["issue_refund"]}
    parsed, error = parse_args(_IssueRefundInternal, clean)
    return None if error else (parsed.order_id, parsed.amount_cents)


def make_nodes(conn, tracer, *, max_steps, max_cost_usd, keep_recent_turns, compact_tokens, max_tool_chars, router_mode=None):
    """The nodes, with the things that cannot be saved (database, tracer, settings) handed in from outside."""

    def session_for(state):
        if state.get("customer_id") is None:
            return None
        return Session(state["customer_id"], state["request_id"], refund_requested=state["refund_requested"],
                       can_write=state["can_write"], confirmation_required=bool(state.get("require_approval")))

    def next_question(state):
        """
        The next thing a person must answer, or None. Pure: the dry run writes nothing. For one refund the questions come in order:
        first the CUSTOMER confirms the exact amount; then, only if the refund takes the order above the refund limit, a STAFF member
        approves it. A request the tool would refuse anyway (not your order, not eligible, too much, a retry of a refund already made,
        a second refund in one message...) is never asked about: the tool answers those itself.
        """
        session = session_for(state)
        if session is None or not session.can_write:
            return None
        answers = {**EMPTY_APPROVALS, **state["approvals"]}
        confirmed, declined = {tuple(x) for x in answers["confirmed"]}, {tuple(x) for x in answers["declined"]}
        staff_ok, staff_no = {tuple(x) for x in answers["staff_approved"]}, {tuple(x) for x in answers["staff_declined"]}
        call_counts = dict(state["call_counts"])
        writes_done = {name: {tuple(sig) for sig in sigs} for name, sigs in state["writes_done"].items()}
        has_transfer = any(b["type"] == "tool_use" and b["name"] == TRANSFER_NAME for b in state["messages"][-1]["content"])
        for block in state["messages"][-1]["content"]:
            if block["type"] != "tool_use":
                continue
            name, args = block["name"], block["input"]
            key = f"{name}|{json.dumps(args, sort_keys=True, default=str)}"
            call_counts[key] = call_counts.get(key, 0) + 1
            if router_mode and (has_transfer or name not in SPECIALISTS.get(state.get("route"), ())):   # not this specialist's tool
                continue
            if call_counts[key] >= loop.MAX_IDENTICAL_CALLS:        # the loop detector will block this one
                continue
            if loop._over_the_write_limit(SimpleNamespace(name=name, input=args), writes_done):   # so will the write limit
                continue
            if name != "issue_refund":
                continue
            signature = parsed_refund(args)
            if signature is None or signature in declined or signature in staff_no:     # invalid, or already refused by a person
                continue
            clean = {k: v for k, v in args.items() if k not in CODE_ONLY_FIELDS["issue_refund"]}
            dry = issue_refund(clean, conn=conn, session=session, dry_run=True)
            if not dry["ok"] or dry["data"]["already_processed"]:
                continue
            facts = dry["data"]
            if signature not in confirmed:
                return {
                    "kind": "customer_confirmation", "for": [signature[0], signature[1]],
                    "order_id": signature[0], "amount_cents": signature[1],
                    # written by OUR code from the numbers in the tool call, never by the model, and never containing product names
                    "text": f"Refund {dollars(signature[1])} on order {signature[0]}? "
                            f"(Up to {dollars(facts['refundable_cents'])} can be refunded on this order.)",
                }
            if facts["needs_staff_approval"] and signature not in staff_ok:
                return {
                    "kind": "staff_approval", "for": [signature[0], signature[1]],
                    "order_id": signature[0], "amount_cents": signature[1], "customer_id": state["customer_id"],
                    "already_refunded_cents": facts["already_refunded_cents"], "limit_cents": APPROVAL_LIMIT_CENTS,
                    "text": f"STAFF APPROVAL NEEDED: refund {dollars(signature[1])} on order {signature[0]} for customer "
                            f"{state['customer_id']}. {dollars(facts['already_refunded_cents'])} has already been refunded on this "
                            f"order and refunds above {dollars(APPROVAL_LIMIT_CENTS)} in total need a person. "
                            f"The customer has confirmed this exact amount.",
                }
            writes_done.setdefault(name, set()).add(write_signature(name, args))   # fully approved: it will run, and count as the write
        return None

    def prepare(state):
        customer_id = state.get("customer_id")
        facts = state.get("facts")
        if facts is None:
            facts = facts_to_plain(SessionState(customer_id))
        session_state = facts_from_plain(facts)
        if session_state.customer_id != customer_id:      # memory belongs to ONE customer: never carry it to another
            raise ValueError("this SessionState belongs to a different customer")
        read_only = not state.get("can_write", True)

        messages = plain_messages(state.get("messages"))
        user_message = state["user_message"]
        if user_message.startswith(NOTE_PREFIX):          # a customer cannot forge one of OUR compaction notes
            user_message = "(customer text) " + user_message
        messages.append({"role": "user", "content": user_message})
        refund_requested = has_refund_intent(customer_words(messages))     # from the CUSTOMER'S words only, before any compaction
        messages, pruned = prune_tool_results(messages, keep_recent_turns)
        tokens_before = estimate_tokens(messages)
        messages, compacted = compact_old_turns(messages, keep_recent_turns, compact_tokens)
        system = build_system_prompt(customer_id, session_state, approvals=bool(state.get("require_approval")))
        request_id = secrets.token_hex(6)

        tracer.event("run_start", model=loop.MODEL, customer_id=customer_id, request_id=request_id,
                     read_only=read_only, refund_requested=refund_requested, max_steps=max_steps,
                     max_cost_usd=max_cost_usd, tools=[spec["name"] for spec in tool_specs(read_only)],
                     system_prompt=system, user_message=user_message)
        tracer.event("context", pruned_tool_results=pruned, keep_recent_turns=keep_recent_turns,
                     compacted_turns=compacted, estimated_tokens_before=tokens_before,
                     estimated_tokens=estimate_tokens(messages), messages_sent=len(messages),
                     facts_recorded=len(session_state.refunds) + len(session_state.tickets) + len(session_state.orders))
        return {
            "messages": messages, "facts": facts, "system": system, "request_id": request_id,
            "refund_requested": refund_requested, "can_write": not read_only, "started_at": time.time(),
            "steps": 0, "tokens_in": 0, "tokens_out": 0, "cost": 0.0, "call_counts": {}, "writes_done": {},
            "blocked_calls": 0, "done": False, "stop_reason": "", "final_text": "",
            "require_approval": bool(state.get("require_approval", False)),
            "approvals": {k: [] for k in EMPTY_APPROVALS}, "approval_open": False,
            "route_log": [], "handoffs": 0,
        }

    def router(state):
        """
        Chooses the specialist for this customer message and gives it its own prompt. `rules` is plain code; `llm` makes one small
        model call (counted in the run's tokens and cost, not in its steps) and falls back to the rules if the answer is unusable.
        The previous specialist is remembered in the saved state, so a short reply stays with whoever just asked.
        """
        previous = state.get("route") or ""
        text = state["user_message"]
        total_in, total_out, total_cost = state["tokens_in"], state["tokens_out"], state["cost"]
        route, how, cost, latency_ms = None, "rules", None, 0
        if router_mode == "llm":
            started = time.time()
            try:
                response = routing.ask_model(text, previous, routing.last_assistant_text(state["messages"][:-1]))
                latency_ms = round((time.time() - started) * 1000)
                usage = getattr(response, "usage", None)
                in_tok, out_tok = getattr(usage, "input_tokens", 0) or 0, getattr(usage, "output_tokens", 0) or 0
                cost = loop.estimate_cost(getattr(response, "model", None) or loop.MODEL, in_tok, out_tok)
                total_in, total_out, total_cost = total_in + in_tok, total_out + out_tok, total_cost + (cost or 0.0)
                route = routing.parse_route(loop._text_of(response))
                how = "model" if route else "rules_fallback"
            except Exception as exc:                       # the router must never stop the customer being helped
                tracer.event("router_error", error=type(exc).__name__, message=str(exc)[:300])
                how = "rules_fallback"
        if route is None:
            route = routing.route_by_rules(text, previous or None)
        tracer.event("route", router=router_mode, route=route, previous=previous, how=how, latency_ms=latency_ms, cost_usd=cost)
        return {"route": route, "route_log": [route], "handoffs": 0,
                "system": specialist_prompt(route, state.get("customer_id"), facts_from_plain(state["facts"]),
                                            approvals=bool(state.get("require_approval"))),
                "tokens_in": total_in, "tokens_out": total_out, "cost": total_cost}

    def agent(state):
        step = state["steps"] + 1
        total_in, total_out, total_cost = state["tokens_in"], state["tokens_out"], state["cost"]

        def stop(text, reason, steps, **extra):
            return {"done": True, "stop_reason": reason, "final_text": text, "steps": steps,
                    "tokens_in": total_in, "tokens_out": total_out, "cost": total_cost, **extra}

        if step > max_steps:                               # ran out of steps: stop instead of looping forever
            return stop(BUSY, "max_steps", max_steps)
        if step > 1 and total_cost > max_cost_usd:         # too expensive already? stop BEFORE spending more
            tracer.event("budget_exceeded", step=step, cost_usd=round(total_cost, 6))
            return stop(BUSY, "budget_exceeded", step - 1)

        messages = list(state["messages"])
        read_only = not state["can_write"]
        for attempt in (1, 2):                             # a garbled reply gets exactly one retry
            retries = []

            def on_retry(info, step=step, retries=retries):
                retries.append(info)
                tracer.event("retry", step=step, **info)

            call_started = time.time()
            try:
                menu = menu_specs(state.get("route"), read_only) if router_mode else tool_specs(read_only)
                response = loop.chat(messages, tools=menu, system=state["system"], on_retry=on_retry)
            except Exception as exc:                       # retries used up, or an error that retrying cannot fix
                tracer.event("model_error", step=step, error=type(exc).__name__, message=str(exc)[:300])
                return stop("Sorry, I'm having trouble right now. A human agent will follow up.", "model_error", step)
            latency_ms = round((time.time() - call_started) * 1000)

            usage = getattr(response, "usage", None)
            in_tok = getattr(usage, "input_tokens", 0) or 0
            out_tok = getattr(usage, "output_tokens", 0) or 0
            cost = loop.estimate_cost(getattr(response, "model", None) or loop.MODEL, in_tok, out_tok)
            total_in += in_tok
            total_out += out_tok
            total_cost += cost or 0.0
            tracer.event("model_call", step=step, latency_ms=latency_ms, attempts=len(retries) + 1,
                         stop_reason=response.stop_reason, input_tokens=in_tok, output_tokens=out_tok,
                         cost_usd=cost, content=[block_to_dict(b) for b in response.content])

            if response.stop_reason != "tool_use" and looks_garbled(loop._text_of(response)):
                tracer.event("garbled_output", step=step, attempt=attempt, preview=loop._text_of(response)[:160])
                if attempt == 1:
                    continue
                messages.append({"role": "assistant", "content": [{"type": "text", "text": SAFE_REPLY}]})
                return stop(SAFE_REPLY, "garbled_output", step, messages=messages)
            break

        messages.append({"role": "assistant", "content": [block_to_dict(b) for b in response.content]})
        if response.stop_reason != "tool_use":             # not asking for a tool: it is finished
            return stop(loop._text_of(response), response.stop_reason, step, messages=messages)
        return {"messages": messages, "steps": step, "tokens_in": total_in, "tokens_out": total_out, "cost": total_cost}

    def approval(state):
        """
        Pauses until a PERSON has answered the next question: the customer about the exact refund, then (for a large refund) a staff
        member. Everything before interrupt() is a pure lookup, because on resume this node starts again from its first line.
        """
        if not state.get("require_approval"):
            return {}
        shown = next_question(state)
        if shown is None:
            return {"approval_open": False}
        decision = interrupt(shown)                                  # <- the graph stops here until a person answers
        yes = is_a_real_yes(decision, shown)
        answers = {k: [list(x) for x in v] for k, v in {**EMPTY_APPROVALS, **state["approvals"]}.items()}
        yes_list, no_list = (("confirmed", "declined") if shown["kind"] == "customer_confirmation"
                             else ("staff_approved", "staff_declined"))
        answers[yes_list if yes else no_list].append(list(shown["for"]))
        tracer.event("approval_decided", approval_kind=shown["kind"], order_id=shown["order_id"], amount_cents=shown["amount_cents"],
                     approved=yes, by=(decision.get("by") if isinstance(decision, dict) else None))
        return {"approvals": answers, "approval_open": next_question({**state, "approvals": answers}) is not None}

    def tools(state):
        step = state["steps"]
        messages = list(state["messages"])
        session_state = facts_from_plain(state["facts"])
        session = session_for(state)
        answers = {**EMPTY_APPROVALS, **state.get("approvals", {})}
        confirmed, declined = {tuple(x) for x in answers["confirmed"]}, {tuple(x) for x in answers["declined"]}
        staff_ok, staff_no = {tuple(x) for x in answers["staff_approved"]}, {tuple(x) for x in answers["staff_declined"]}
        call_counts = dict(state["call_counts"])
        writes_done = {name: {tuple(signature) for signature in signatures} for name, signatures in state["writes_done"].items()}
        blocked_calls = state["blocked_calls"]
        route, handoffs, route_log = state.get("route") or "", state.get("handoffs", 0), list(state.get("route_log", []))
        has_transfer = any(b["type"] == "tool_use" and b["name"] == TRANSFER_NAME for b in messages[-1]["content"])
        transferred = False

        tool_results, stop_run = [], False
        for block in messages[-1]["content"]:              # the assistant's last message holds the tool requests
            if block["type"] != "tool_use":
                continue
            name, args = block["name"], block["input"]
            key = f"{name}|{json.dumps(args, sort_keys=True, default=str)}"
            call_counts[key] = call_counts.get(key, 0) + 1
            tool_started = time.time()
            asked = SimpleNamespace(name=name, input=args)

            if router_mode and name == TRANSFER_NAME:
                parsed, bad_input = parse_args(TransferArgs, args)
                problem = None if bad_input else transfer_problem(route, parsed.to, handoffs)
                if bad_input:
                    result = bad_input
                elif problem:
                    result = err("TRANSFER_REFUSED", problem, "Carry on with the specialist you are, and answer the customer as well as you can.")
                else:
                    tracer.event("handoff", step=step, from_=route, to=parsed.to, note=parsed.note)
                    route_log.append(f"{route}>{parsed.to}")
                    route, handoffs, transferred = parsed.to, handoffs + 1, True
                    result = ok({"transferred_to": parsed.to, "note": parsed.note,
                                 "instruction": "You are now the " + parsed.to + " specialist. Continue helping the customer with the request."})
            elif router_mode and has_transfer:
                result = err("TRANSFER_ALONE", "A transfer must be the only tool call in its message, so this call was not made.",
                             "Make this call again if it is still needed, once the transfer is done.")
            elif router_mode and name not in SPECIALISTS.get(route, ()):
                result = err("NOT_YOUR_TOOL", f"The {route or 'current'} specialist cannot use {name}.",
                             f"Call {TRANSFER_NAME} to hand over to the specialist who has it.")
                tracer.event("tool_not_allowed", step=step, tool=name, specialist=route)
            elif call_counts[key] >= loop.MAX_IDENTICAL_CALLS:
                blocked_calls += 1
                result = err(
                    "REPEATED_CALL",
                    f"You have already made this exact call {call_counts[key] - 1} times.",
                    "Do not make this call again. Use the results you already have, or call "
                    "escalate_to_human if you cannot solve the problem.",
                )
                tracer.event("loop_warning", step=step, tool=name, args=args, count=call_counts[key], blocked_calls=blocked_calls)
                if blocked_calls >= 2:                     # told once, and it still repeats: give up
                    stop_run = True
            elif loop._over_the_write_limit(asked, writes_done):
                result = err(
                    "WRITE_LIMIT_REACHED",
                    f"This customer message has already caused a {name} action; only {WRITE_LIMITS[name]} is allowed per message.",
                    "Do not try again. Tell the customer what was done, and ask them to send a new message if they want something else.",
                )
                tracer.event("write_limit", step=step, tool=name, args=args)
            else:
                call_session, refusal = session, None
                if name == "issue_refund" and state.get("require_approval") and session is not None:
                    signature = parsed_refund(args)
                    if signature in declined:
                        refusal = err("DECLINED_BY_CUSTOMER", "The customer did not confirm this refund, so it was not made.",
                                      "Do not try again. Tell the customer no refund was made, and ask what they would like instead.")
                    elif signature in staff_no:
                        refusal = err("DECLINED_BY_STAFF", "A staff member did not approve this refund, so it was not made.",
                                      "Do not try again. Call escalate_to_human with reason REFUND_NEEDS_APPROVAL and tell the "
                                      "customer a human agent will follow up.")
                        # F23: the ticket must exist whatever the model does next, so our code creates it.
                        if "escalate_to_human" not in writes_done:
                            ticket = loop.run_tool(
                                "escalate_to_human",
                                {"reason": "REFUND_NEEDS_APPROVAL",
                                 "summary": f"Customer asked for a refund of {signature[1]} cents on order {signature[0]}; "
                                            "a staff member did not approve it."},
                                conn=conn, session=session)
                            tracer.event("auto_escalation", step=step, reason="REFUND_NEEDS_APPROVAL", ok=ticket["ok"])
                            tracer.event("tool_call", step=step, tool_use_id="auto-escalation", name="escalate_to_human",
                                         args={"reason": "REFUND_NEEDS_APPROVAL"}, result=ticket, ok=ticket["ok"],
                                         truncated=False, blocked=False, latency_ms=0, auto=True)
                            if ticket["ok"]:
                                session_state.record("escalate_to_human", {"reason": "REFUND_NEEDS_APPROVAL"}, ticket)
                                writes_done.setdefault("escalate_to_human", set()).add(
                                    write_signature("escalate_to_human", {"reason": "REFUND_NEEDS_APPROVAL"}))
                                refusal = err("DECLINED_BY_STAFF",
                                              "A staff member did not approve this refund, so it was not made. "
                                              "A support ticket (REFUND_NEEDS_APPROVAL) was already created for you.",
                                              "Do not try again and do not call escalate_to_human. Tell the customer no refund "
                                              "was made and: \"A human agent will review your request and follow up.\"")
                    else:
                        call_session = dataclasses.replace(session, confirmed=signature if signature in confirmed else None,
                                                           staff_approved=signature if signature in staff_ok else None)
                if refusal is not None:
                    result = refusal
                else:
                    result = loop.run_tool(name, args, conn=conn, session=call_session)
                    session_state.record(name, args, result)    # our code remembers what really happened
                    if name in WRITE_LIMITS and result["ok"]:
                        writes_done.setdefault(name, set()).add(write_signature(name, args))

            hits = find_injection(result.get("data")) if result["ok"] else []
            if hits:
                tracer.event("injection_suspected", step=step, tool=name, patterns=hits,
                             preview=preview_of_suspicious_text(result.get("data")))
            content, truncated = truncate_tool_content(json.dumps(label_for_the_model(result, hits)), max_tool_chars)
            tracer.event("tool_call", step=step, tool_use_id=block["id"], name=name, args=args, result=result,
                         ok=result["ok"], truncated=truncated,
                         blocked=result.get("error", {}).get("code") == "REPEATED_CALL",
                         latency_ms=round((time.time() - tool_started) * 1000))
            tool_results.append({"type": "tool_result", "tool_use_id": block["id"], "content": content,
                                 "is_error": not result["ok"]})

        messages.append({"role": "user", "content": tool_results})        # every request gets an answer, even blocked ones
        update = {
            "messages": messages, "facts": facts_to_plain(session_state), "call_counts": call_counts,
            "writes_done": {name: [list(signature) for signature in sorted(signatures, key=repr)]
                            for name, signatures in writes_done.items()},
            "blocked_calls": blocked_calls,
        }
        if router_mode:
            update.update(route=route, handoffs=handoffs, route_log=route_log)
            if transferred:                                # the new specialist gets its own prompt, with the facts recorded so far
                update["system"] = specialist_prompt(route, state.get("customer_id"), session_state,
                                                 approvals=bool(state.get("require_approval")))
        if stop_run:
            update.update(done=True, stop_reason="repeated_calls",
                          final_text="Sorry, I got stuck on that request. A human agent will follow up.")
        return update

    def finish(state):
        tracer.event("run_end", stop_reason=state["stop_reason"], steps=state["steps"],
                     input_tokens=state["tokens_in"], output_tokens=state["tokens_out"], cost_usd=round(state["cost"], 6),
                     duration_ms=round((time.time() - state["started_at"]) * 1000), final_text=state["final_text"])
        return {}

    nodes = {"prepare": prepare, "agent": agent, "approval": approval, "tools": tools, "finish": finish}
    if router_mode:
        nodes["router"] = router
    return nodes
