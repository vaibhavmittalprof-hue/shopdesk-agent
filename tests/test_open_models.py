import json
from types import SimpleNamespace as NS

import httpx
import pytest

from shopdesk import llm, llm_check, llm_openai, pricing
from shopdesk.llm_openai import (LLMConnectionError, LLMServerError, LLMTimeout, chat_openai_compat,
                                 from_openai_response, is_retryable_http, to_openai_messages, to_openai_tools)

TOOL = {"name": "get_order", "description": "Look up an order.",
        "input_schema": {"type": "object", "properties": {"order_id": {"type": "integer"}}, "required": ["order_id"]}}


def reply(content=None, tool_calls=None, finish="stop", prompt=100, completion=20):
    message = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {"model": "qwen3:8b", "choices": [{"message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": completion}}


def call(name="get_order", arguments='{"order_id": 1001}', call_id="call_abc"):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def fake_server(*answers):
    """A pretend model server: returns the given answers in order and remembers every request."""
    seen, queue = [], list(answers)

    def handler(request):
        seen.append({"url": str(request.url), "headers": dict(request.headers), "body": json.loads(request.content)})
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, httpx.Response):
            return item
        return httpx.Response(200, json=item)

    return httpx.MockTransport(handler), seen


def ask(transport, messages=None, **kwargs):
    return chat_openai_compat(messages or [{"role": "user", "content": "hi"}], transport=transport,
                              sleep=lambda seconds: None, **kwargs)


# ---------- our format -> the server's format ----------

def test_tools_are_wrapped_as_functions():
    assert to_openai_tools([TOOL]) == [{"type": "function", "function": {
        "name": "get_order", "description": "Look up an order.", "parameters": TOOL["input_schema"]}}]


def test_the_system_prompt_comes_first_and_text_messages_pass_through():
    out = to_openai_messages([{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}], system="Be kind.")
    assert out == [{"role": "system", "content": "Be kind."}, {"role": "user", "content": "hello"},
                   {"role": "assistant", "content": "hi"}]


def test_a_tool_request_becomes_tool_calls_with_json_arguments():
    blocks = [NS(type="text", text="Let me check."), NS(type="tool_use", id="t1", name="get_order", input={"order_id": 1001})]
    out = to_openai_messages([{"role": "assistant", "content": blocks}])
    assert out == [{"role": "assistant", "content": "Let me check.",
                    "tool_calls": [{"id": "t1", "type": "function",
                                    "function": {"name": "get_order", "arguments": '{"order_id": 1001}'}}]}]


def test_a_reply_that_is_only_tool_calls_has_no_text():
    out = to_openai_messages([{"role": "assistant", "content": [NS(type="tool_use", id="t1", name="x", input={})]}])
    assert out[0]["content"] is None and out[0]["tool_calls"][0]["function"]["arguments"] == "{}"


def test_tool_results_become_separate_tool_messages_in_order():
    results = [{"type": "tool_result", "tool_use_id": "a", "content": '{"ok": true}', "is_error": False},
               {"type": "tool_result", "tool_use_id": "b", "content": '{"ok": false}', "is_error": True}]
    out = to_openai_messages([{"role": "user", "content": results}])
    assert out == [{"role": "tool", "tool_call_id": "a", "content": '{"ok": true}'},
                   {"role": "tool", "tool_call_id": "b", "content": '{"ok": false}'}]


def test_blocks_given_as_plain_dicts_work_too():
    blocks = [{"type": "text", "text": "ok"}, {"type": "tool_use", "id": "t9", "name": "x", "input": {"a": 1}}]
    out = to_openai_messages([{"role": "assistant", "content": blocks}])
    assert out[0]["tool_calls"][0]["id"] == "t9" and out[0]["content"] == "ok"


def test_a_whole_conversation_in_the_shape_the_agent_loop_produces():
    conversation = [
        {"role": "user", "content": "Where is order 1001?"},
        {"role": "assistant", "content": [NS(type="tool_use", id="t1", name="get_order", input={"order_id": 1001})]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "{}", "is_error": False}]},
        {"role": "assistant", "content": [NS(type="text", text="It was delivered.")]},
    ]
    roles = [m["role"] for m in to_openai_messages(conversation, system="s")]
    assert roles == ["system", "user", "assistant", "tool", "assistant"]


# ---------- the server's format -> our format ----------

def test_a_text_answer_looks_like_an_anthropic_reply():
    r = from_openai_response(reply("Hello!"), "m")
    assert [b.type for b in r.content] == ["text"] and r.content[0].text == "Hello!"
    assert r.stop_reason == "end_turn" and r.usage.input_tokens == 100 and r.usage.output_tokens == 20
    assert r.model == "qwen3:8b"


def test_tool_calls_become_tool_use_blocks_even_when_the_server_says_stop():
    r = from_openai_response(reply("Checking.", [call()], finish="stop"), "m")
    assert [b.type for b in r.content] == ["text", "tool_use"]
    block = r.content[1]
    assert (block.id, block.name, block.input) == ("call_abc", "get_order", {"order_id": 1001})
    assert r.stop_reason == "tool_use"


def test_arguments_already_parsed_into_a_dict_are_accepted():
    r = from_openai_response(reply(None, [call(arguments={"order_id": 5})]), "m")
    assert r.content[0].input == {"order_id": 5}


def test_unreadable_arguments_are_kept_so_the_tool_can_reject_them():
    r = from_openai_response(reply(None, [call(arguments="{not json")]), "m")
    assert "_unparsable_arguments" in r.content[0].input and r.stop_reason == "tool_use"


def test_a_missing_call_id_is_made_up_and_unique():
    a = from_openai_response(reply(None, [call(call_id=None)]), "m").content[0].id
    b = from_openai_response(reply(None, [call(call_id=None)]), "m").content[0].id
    assert a.startswith("call_") and a != b


def test_reasoning_in_think_tags_is_removed():
    r = from_openai_response(reply("<think>let me reason about this</think>The answer is 42."), "m")
    assert r.content[0].text == "The answer is 42."


def test_a_cut_off_answer_is_reported_as_max_tokens_and_an_empty_one_has_no_blocks():
    assert from_openai_response(reply("partial", finish="length"), "m").stop_reason == "max_tokens"
    assert from_openai_response(reply(None), "m").content == []


# ---------- the HTTP call ----------

def test_the_request_goes_to_the_chat_endpoint_with_sensible_defaults():
    transport, seen = fake_server(reply("hi"))
    ask(transport, tools=[TOOL], system="Be kind.")
    request = seen[0]
    assert request["url"] == "http://localhost:11434/v1/chat/completions"
    assert request["headers"]["authorization"] == "Bearer ollama"
    body = request["body"]
    assert body["model"] == "qwen3:8b" and body["stream"] is False
    assert body["temperature"] == 0.2 and body["max_tokens"] == 2048
    assert body["messages"][0] == {"role": "system", "content": "Be kind."}
    assert body["tools"][0]["function"]["name"] == "get_order"


def test_no_tools_key_is_sent_when_there_are_no_tools():
    transport, seen = fake_server(reply("hi"))
    ask(transport)
    assert "tools" not in seen[0]["body"]


def test_settings_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "https://api.example.com/openai/v1/")
    monkeypatch.setenv("LLM_API_KEY", "secret-key")
    monkeypatch.setenv("LLM_TEMPERATURE", "0.7")
    monkeypatch.setenv("LLM_MAX_TOKENS", "512")
    monkeypatch.setenv("LLM_EXTRA_BODY", '{"top_p": 0.9}')
    transport, seen = fake_server(reply("hi"))
    ask(transport, model="llama3.1:8b")
    assert seen[0]["url"] == "https://api.example.com/openai/v1/chat/completions"
    assert seen[0]["headers"]["authorization"] == "Bearer secret-key"
    body = seen[0]["body"]
    assert (body["model"], body["temperature"], body["max_tokens"], body["top_p"]) == ("llama3.1:8b", 0.7, 512, 0.9)


def test_a_temporary_server_error_is_retried():
    transport, seen = fake_server(httpx.Response(503, text="busy"), reply("hi"))
    retries = []
    result = ask(transport, on_retry=retries.append)
    assert result.content[0].text == "hi" and len(seen) == 2 and retries[0]["attempt"] == 1


def test_a_rate_limit_waits_at_least_as_long_as_the_server_asks():
    transport, _ = fake_server(httpx.Response(429, text="slow down", headers={"retry-after": "7"}), reply("hi"))
    waits = []
    chat_openai_compat([{"role": "user", "content": "hi"}], transport=transport, sleep=waits.append)
    assert waits and waits[0] >= 7


def test_our_own_mistake_is_not_retried_and_the_servers_explanation_is_kept():
    transport, seen = fake_server(httpx.Response(400, text='{"error": "gemma:2b does not support tools"}'), reply("never"))
    with pytest.raises(LLMServerError, match="does not support tools"):
        ask(transport)
    assert len(seen) == 1


def test_a_server_that_is_not_running_is_retried_then_explained():
    boom = httpx.ConnectError("All connection attempts failed")
    transport, seen = fake_server(boom, boom, boom, boom, reply("never"))
    with pytest.raises(LLMConnectionError, match="is the model server running"):
        ask(transport)
    assert len(seen) == 4                        # four attempts in total, then it gives up


def test_a_timeout_is_not_retried():
    transport, seen = fake_server(httpx.ReadTimeout("too slow"), reply("never"))
    with pytest.raises(LLMTimeout, match="LLM_TIMEOUT"):
        ask(transport)
    assert len(seen) == 1


def test_which_errors_count_as_temporary():
    assert is_retryable_http(LLMConnectionError("x")) and is_retryable_http(LLMServerError(500, "x"))
    assert is_retryable_http(LLMServerError(429, "x")) and is_retryable_http(LLMServerError(408, "x"))
    assert not is_retryable_http(LLMServerError(400, "x")) and not is_retryable_http(LLMServerError(401, "x"))
    assert not is_retryable_http(LLMTimeout("x")) and not is_retryable_http(ValueError("x"))


def test_the_tool_call_ids_stay_consistent_across_a_full_round_trip():
    """The id the server invents or sends must come back on the tool result, or the server rejects the conversation."""
    transport, seen = fake_server(reply(None, [call(call_id="call_xyz")]), reply("Done."))
    first = ask(transport, tools=[TOOL])
    follow_up = [{"role": "user", "content": "go"}, {"role": "assistant", "content": first.content},
                 {"role": "user", "content": [{"type": "tool_result", "tool_use_id": first.content[0].id,
                                               "content": '{"ok": true}', "is_error": False}]}]
    ask(transport, follow_up, tools=[TOOL])
    messages = seen[1]["body"]["messages"]
    assert messages[1]["tool_calls"][0]["id"] == "call_xyz"
    assert messages[2] == {"role": "tool", "tool_call_id": "call_xyz", "content": '{"ok": true}'}


def test_a_made_up_id_is_also_consistent():
    transport, seen = fake_server(reply(None, [call(call_id=None)]), reply("Done."))
    first = ask(transport, tools=[TOOL])
    made_up = first.content[0].id
    follow_up = [{"role": "assistant", "content": first.content},
                 {"role": "user", "content": [{"type": "tool_result", "tool_use_id": made_up, "content": "{}", "is_error": False}]}]
    ask(transport, follow_up, tools=[TOOL])
    messages = seen[1]["body"]["messages"]
    assert messages[0]["tool_calls"][0]["id"] == made_up and messages[1]["tool_call_id"] == made_up


# ---------- switching providers ----------

def test_the_default_provider_is_anthropic(monkeypatch):
    assert llm.provider() == "anthropic"
    sentinel = object()
    monkeypatch.setattr(llm.client.messages, "create", lambda **kwargs: sentinel)
    assert llm.chat([{"role": "user", "content": "hi"}]) is sentinel


def test_the_setting_routes_the_call_to_the_open_model_adapter(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai_compat")
    seen = {}
    monkeypatch.setattr(llm_openai, "chat_openai_compat", lambda messages, **kwargs: seen.update(kwargs) or "adapter reply")
    monkeypatch.setattr(llm, "MODEL", "qwen3:8b")
    assert llm.chat([{"role": "user", "content": "hi"}], tools=[TOOL], system="s") == "adapter reply"
    assert seen["model"] == "qwen3:8b" and seen["tools"] == [TOOL] and seen["system"] == "s"


def test_an_unknown_provider_is_an_error(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "magic")
    with pytest.raises(ValueError, match="LLM_PROVIDER"):
        llm.provider()


def test_the_report_line_says_where_the_model_runs(monkeypatch):
    monkeypatch.setattr(llm, "MODEL", "qwen3:8b")
    assert llm.describe() == "qwen3:8b"
    monkeypatch.setenv("LLM_PROVIDER", "openai_compat")
    assert llm.describe() == "qwen3:8b via http://localhost:11434/v1"


# ---------- cost ----------

def test_a_model_on_your_own_computer_costs_nothing(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai_compat")
    assert pricing.estimate_cost("qwen3:8b", 5000, 500) == 0.0
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:8080/v1")
    assert pricing.estimate_cost("anything", 1, 1) == 0.0


def test_a_hosted_open_model_has_an_unknown_price_not_a_free_one(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai_compat")
    monkeypatch.setenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
    assert pricing.estimate_cost("some-model", 1000, 100) is None


def test_claude_prices_are_unchanged():
    assert pricing.estimate_cost("claude-haiku-4-5-20251001", 1_000_000, 1_000_000) == 6.0
    assert pricing.estimate_cost("not-a-model", 10, 10) is None


# ---------- the checker ----------

def good_model(messages, tools=None, system=None, **kwargs):
    last = messages[-1]
    if not isinstance(last["content"], str):                                   # a tool result came back
        return NS(content=[NS(type="text", text="17 plus 25 is 42.")], stop_reason="end_turn", usage=NS(input_tokens=50, output_tokens=5))
    if "add tool" in last["content"]:
        return NS(content=[NS(type="tool_use", id="c1", name="add", input={"a": 17, "b": 25})], stop_reason="tool_use", usage=NS(input_tokens=50, output_tokens=5))
    if "secret code word" in last["content"]:
        return NS(content=[NS(type="text", text=llm_check.SECRET)], stop_reason="end_turn",
                  usage=NS(input_tokens=llm_check.EXPECTED_PROMPT_TOKENS + 60, output_tokens=4))
    return NS(content=[NS(type="text", text="ready")], stop_reason="end_turn", usage=NS(input_tokens=10, output_tokens=2))


def run(chat, **kwargs):
    lines = []
    ok = llm_check.run_checks(chat, out=lines.append, **kwargs)
    return ok, "\n".join(lines)


def test_a_good_model_passes_all_four_checks():
    ok, report = run(good_model)
    assert ok and report.count("[PASS]") == 4 and "can drive the agent" in report


def test_a_model_that_never_calls_tools_fails_with_advice():
    def no_tools(messages, tools=None, system=None, **kwargs):
        return NS(content=[NS(type="text", text="It is 42.")], stop_reason="end_turn", usage=NS(input_tokens=5, output_tokens=5))
    ok, report = run(no_tools, skip_context=True)
    assert not ok and "[FAIL] calls a tool" in report and "qwen3:8b" in report


def test_a_server_that_cuts_off_long_prompts_is_caught_and_the_fix_is_named():
    def truncating(messages, tools=None, system=None, **kwargs):
        if "secret code word" in str(messages[-1]["content"]):
            return NS(content=[NS(type="text", text="I don't know.")], stop_reason="end_turn", usage=NS(input_tokens=4096, output_tokens=5))
        return good_model(messages, tools, system)
    ok, report = run(truncating)
    assert not ok and "[FAIL] context window" in report
    assert "4096" in report and "OLLAMA_CONTEXT_LENGTH" in report


def test_a_server_that_is_down_fails_every_check_without_crashing():
    def down(*args, **kwargs):
        raise LLMConnectionError("cannot reach http://localhost:11434/v1")
    ok, report = run(down)
    assert not ok and report.count("[FAIL]") == 4 and "Is Ollama running" in report


def test_the_slow_context_check_can_be_skipped():
    ok, report = run(good_model, skip_context=True)
    assert ok and report.count("[PASS]") == 3


# ---------- patience and pacing for rate-limited free tiers ----------

@pytest.fixture(autouse=True)
def forget_the_last_call():
    llm_openai._last_call["t"] = None


def test_pacing_waits_between_calls_when_asked_to(monkeypatch):
    monkeypatch.setenv("LLM_MIN_SECONDS_BETWEEN_CALLS", "20")
    waits, now = [], [100.0]
    llm_openai._pace(waits.append, lambda: now[0])           # first call: no wait
    now[0] = 108.0
    llm_openai._pace(waits.append, lambda: now[0])           # 8 s later: wait the missing 12 s
    now[0] = 140.0
    llm_openai._pace(waits.append, lambda: now[0])           # long enough since the last call: no wait
    assert waits == [12.0]


def test_pacing_is_off_by_default():
    waits = []
    llm_openai._pace(waits.append, lambda: 1.0)
    llm_openai._pace(waits.append, lambda: 1.0)
    assert waits == []


def test_every_chat_call_is_paced(monkeypatch):
    monkeypatch.setenv("LLM_MIN_SECONDS_BETWEEN_CALLS", "30")
    transport, _ = fake_server(reply("a"), reply("b"))
    waits = []
    ticks = iter([0.0, 5.0, 5.0])        # call 1 at t=0; call 2 at t=5 (waits 25 s), then reads the clock again
    for _ in range(2):
        chat_openai_compat([{"role": "user", "content": "hi"}], transport=transport,
                           sleep=waits.append, clock=lambda: next(ticks))
    assert waits == [25.0]


def test_the_number_of_tries_can_be_raised_or_lowered(monkeypatch):
    monkeypatch.setenv("LLM_RETRY_ATTEMPTS", "2")
    transport, seen = fake_server(httpx.Response(503, text="x"), httpx.Response(503, text="x"), reply("never"))
    with pytest.raises(LLMServerError):
        ask(transport)
    assert len(seen) == 2
    monkeypatch.setenv("LLM_RETRY_ATTEMPTS", "6")
    transport, seen = fake_server(*[httpx.Response(503, text="x")] * 5, reply("finally"))
    assert ask(transport).content[0].text == "finally" and len(seen) == 6


def test_a_long_rate_limit_wait_is_allowed_when_the_cap_is_raised(monkeypatch):
    monkeypatch.setenv("LLM_RETRY_CAP_SECONDS", "65")
    transport, _ = fake_server(httpx.Response(429, text="slow", headers={"retry-after": "45"}), reply("hi"))
    waits = []
    chat_openai_compat([{"role": "user", "content": "hi"}], transport=transport, sleep=waits.append)
    assert waits[0] >= 45
    transport, _ = fake_server(httpx.Response(429, text="slow", headers={"retry-after": "45"}), reply("hi"))
    waits.clear()
    monkeypatch.delenv("LLM_RETRY_CAP_SECONDS")
    chat_openai_compat([{"role": "user", "content": "hi"}], transport=transport, sleep=waits.append)
    assert waits[0] <= 20                                       # the default cap


# ---------- the context check, sized for a small computer ----------

def test_the_context_check_can_use_a_smaller_prompt():
    def server(messages, tools=None, system=None, **kwargs):
        prompt = str(messages[-1]["content"])
        return NS(content=[NS(type="text", text=llm_check.SECRET)], stop_reason="end_turn",
                  usage=NS(input_tokens=len(prompt) // 4 + 20, output_tokens=3))
    ok, detail, _ = llm_check.check_context(server, tokens=3000)
    assert ok and f"roughly {len(llm_check.make_filler(3000)) // 4}" in detail


def test_a_small_prompt_still_catches_a_server_capped_at_4096():
    def capped(messages, tools=None, system=None, **kwargs):
        return NS(content=[NS(type="text", text="no idea")], stop_reason="end_turn",
                  usage=NS(input_tokens=4096, output_tokens=3))
    ok, _, advice = llm_check.check_context(capped, tokens=6000)
    assert not ok and "OLLAMA_CONTEXT_LENGTH" in advice


# ---------- a daily limit is not worth waiting for ----------

def test_a_limit_that_resets_in_an_hour_is_not_retried():
    transport, seen = fake_server(httpx.Response(429, text="tokens per day reached", headers={"retry-after": "3600"}), reply("never"))
    with pytest.raises(LLMServerError, match="tokens per day"):
        ask(transport)
    assert len(seen) == 1


def test_a_limit_that_resets_in_under_a_minute_is_still_retried():
    transport, seen = fake_server(httpx.Response(429, text="tokens per minute", headers={"retry-after": "45"}), reply("ok"))
    assert ask(transport).content[0].text == "ok" and len(seen) == 2
