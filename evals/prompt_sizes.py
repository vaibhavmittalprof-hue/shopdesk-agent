"""
WHAT DOES EACH MODEL CALL CARRY?   python -m evals.prompt_sizes [--calls N]

Every model call sends the system prompt and the tool menu, on top of the conversation. This prints that fixed part for the single agent
and for each specialist, and works out when the multi-agent version could save tokens. It is arithmetic on your own prompts: no API, no cost.
The size is estimated the way the agent itself does it (4 characters per token). It leaves out the conversation itself, so it is an
estimate of the FIXED input only, not a prediction of the whole bill.
"""
import json
import sys

from shopdesk.agent.prompts import build_system_prompt
from shopdesk.multi import router as routing
from shopdesk.multi.specialists import SPECIALISTS, menu_specs, specialist_prompt
from shopdesk.tools.registry import tool_specs


def tokens_of(text: str) -> int:
    return max(1, len(text) // 4)


def sizes():
    """{name: tokens per model call} for the single agent, each specialist, and one model-router call."""
    table = {"single agent": tokens_of(build_system_prompt(1)) + tokens_of(json.dumps(tool_specs()))}
    for name in SPECIALISTS:
        table[name] = tokens_of(specialist_prompt(name, 1)) + tokens_of(json.dumps(menu_specs(name)))
    sample = routing.router_messages("Where is order 1001?", "orders", "Order 1001 was delivered.")[0]["content"]
    table["model router (per message)"] = tokens_of(routing.ROUTER_PROMPT) + tokens_of(sample)
    return table


def savings(table, calls_per_message: int):
    """Tokens saved per customer message by each specialist (positive = cheaper than the single agent), for both routers."""
    out = {}
    for name in SPECIALISTS:
        saved = (table["single agent"] - table[name]) * calls_per_message
        out[name] = {"rules": saved, "model": saved - table["model router (per message)"]}
    return out


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    calls = int(argv[argv.index("--calls") + 1]) if "--calls" in argv else 3
    table = sizes()
    base = table["single agent"]
    print("\nFIXED INPUT PER MODEL CALL (system prompt + tool menu), in estimated tokens")
    for name, value in table.items():
        change = "" if name == "single agent" or name.startswith("model") else f"   ({(value - base) / base:+.0%} vs the single agent)"
        print(f"  {name:<28}{value:>6}{change}")
    print(f"\nTOKENS SAVED PER CUSTOMER MESSAGE if the specialist makes {calls} model calls (negative = costs MORE than the single agent)")
    print(f"  {'':<10}{'rules router':>14}{'model router':>14}")
    for name, value in savings(table, calls).items():
        print(f"  {name:<10}{value['rules']:>14}{value['model']:>14}")
    print("\nA hand-over costs one extra model call, so each one eats into the saving. Change the assumption with --calls N.")


if __name__ == "__main__":
    main()
