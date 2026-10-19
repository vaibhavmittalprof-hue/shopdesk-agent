"""
Check that a model server can drive the ShopDesk agent.      python -m shopdesk.llm_check

Four quick checks, with advice for each failure:
  1. the server is reachable and answers
  2. the model can ask for a tool (function calling)
  3. the model understands a tool's result
  4. the server's context window is big enough (many servers silently cut the start of long prompts!)
Use --skip-context to leave out check 4 (it sends a long prompt, which is slow on a weak computer), or
--context-tokens 5000 to test a smaller prompt (the default is 7000; the agent itself needs about 4000 or more).
"""
import json
import sys

SECRET = "PINEAPPLE-42"
ADD_TOOL = {
    "name": "add",
    "description": "Add two whole numbers and return the sum.",
    "input_schema": {"type": "object",
                     "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                     "required": ["a", "b"]},
}
SENTENCE = "The quick brown fox jumps over the lazy dog. "      # 45 characters, roughly 10 tokens
DEFAULT_CONTEXT_TOKENS = 7000


def make_filler(tokens):
    return SENTENCE * max(1, tokens * 4 // len(SENTENCE))


FILLER = make_filler(DEFAULT_CONTEXT_TOKENS)
EXPECTED_PROMPT_TOKENS = len(FILLER) // 4


def _text(response):
    return "".join(b.text for b in response.content if b.type == "text")


def _tool_calls(response):
    return [b for b in response.content if b.type == "tool_use"]


def check_reachable(chat):
    response = chat([{"role": "user", "content": "Reply with the single word: ready"}], system="You are a test.")
    text = _text(response)
    return bool(text.strip()), f"the model said: {text.strip()[:60]!r}", \
        "the server answered with nothing. Is a model loaded? Try a bigger model."


def check_tool_call(chat):
    response = chat([{"role": "user", "content": "What is 17 plus 25? You must use the add tool."}],
                    tools=[ADD_TOOL], system="You are a helpful assistant.")
    calls = _tool_calls(response)
    if not calls:
        return False, f"no tool call; the model said: {_text(response).strip()[:80]!r}", \
            "this model does not call tools reliably. Pick one that supports tools (for example qwen3:8b)."
    call = calls[0]
    ok = call.name == "add" and {call.input.get("a"), call.input.get("b")} == {17, 25}
    return ok, f"called {call.name}({json.dumps(call.input)})", \
        "it called a tool but with wrong or unreadable arguments; a bigger model usually fixes this."


def check_tool_result(chat):
    first = chat([{"role": "user", "content": "What is 17 plus 25? You must use the add tool."}],
                 tools=[ADD_TOOL], system="You are a helpful assistant.")
    calls = _tool_calls(first)
    if not calls:
        return False, "skipped: no tool call to answer", "fix check 2 first."
    messages = [
        {"role": "user", "content": "What is 17 plus 25? You must use the add tool."},
        {"role": "assistant", "content": first.content},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": calls[0].id,
                                      "content": json.dumps({"ok": True, "data": {"sum": 42}}), "is_error": False}]},
    ]
    second = chat(messages, tools=[ADD_TOOL], system="You are a helpful assistant.")
    text = _text(second)
    return second.stop_reason != "tool_use" and "42" in text, f"the model said: {text.strip()[:80]!r}", \
        "the model did not use the tool's result. Look at the server's tool-calling support for this model."


def check_context(chat, tokens=DEFAULT_CONTEXT_TOKENS):
    filler = make_filler(tokens)
    expected = len(filler) // 4
    prompt = (f"The secret code word is {SECRET}. Remember it.\n\n{filler}\n\n"
              f"What was the secret code word at the very beginning? Answer with the word only.")
    response = chat([{"role": "user", "content": prompt}], system="You are a helpful assistant.")
    seen = response.usage.input_tokens
    found = SECRET in _text(response)
    capped = 0 < seen < expected * 0.8
    detail = f"the server counted {seen} prompt tokens (we sent roughly {expected}); " \
             f"{'it remembered the code word' if found else 'it forgot the code word'}"
    advice = ("the server is CUTTING OFF the start of long prompts. Your agent's own instructions are about "
              "3,000 tokens, so it would silently lose them. For Ollama set OLLAMA_CONTEXT_LENGTH=16384 "
              "(quit and restart Ollama), then run `ollama ps` and check the CONTEXT column.")
    return found and not capped, detail, advice


def run_checks(chat, skip_context=False, context_tokens=DEFAULT_CONTEXT_TOKENS, out=print):
    checks = [("server answers", check_reachable), ("calls a tool", check_tool_call),
              ("uses a tool result", check_tool_result)]
    if not skip_context:
        checks.append(("context window big enough (slow)", lambda c: check_context(c, context_tokens)))
    results = []
    for name, check in checks:
        try:
            ok, detail, advice = check(chat)
        except Exception as exc:                       # a connection or server error is a failed check, not a crash
            ok, detail, advice = False, f"{type(exc).__name__}: {str(exc)[:200]}", \
                "the server is not working. Is Ollama running, and is the model name right (ollama list)?"
        results.append(ok)
        out(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        if not ok:
            out(f"       -> {advice}")
    out("\nAll checks passed: this model can drive the agent." if all(results) else
        "\nSome checks failed. Fix them before running the agent or the evaluation.")
    return all(results)


def main():
    from shopdesk.llm import chat, describe
    print(f"Checking: {describe()}\n")
    tokens = DEFAULT_CONTEXT_TOKENS
    if "--context-tokens" in sys.argv:
        tokens = int(sys.argv[sys.argv.index("--context-tokens") + 1])
    return 0 if run_checks(chat, skip_context="--skip-context" in sys.argv, context_tokens=tokens) else 1


if __name__ == "__main__":
    sys.exit(main())
