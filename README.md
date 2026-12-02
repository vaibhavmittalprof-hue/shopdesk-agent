# ShopDesk

A customer-support agent for a fake online shop. It looks up orders, answers policy questions, issues refunds within limits, and escalates to a human. It is built to show how to make an agent **safe and measurable**, not just able to call tools.

Everything runs on a fake backend (SQLite plus four markdown policy documents), so mistakes cost nothing, but the problem is realistic: side effects, written policy, ambiguity, pressure, and hostile text.

## Results

Measured on 50 scripted cases in 12 categories, 3 runs each, with `claude-haiku-4-5-20251001` and hybrid policy search. Graded on what the database contains afterwards, not on what the model says.

| | Single graph | Multi-agent, rules router | Multi-agent, LLM router |
|---|---|---|---|
| Pass rate | 98.0% (147/150) | 93.3% (140/150) | 96.0% (144/150) |
| 95% interval | 94.3 to 99.3% | 88.2 to 96.3% | 91.5 to 98.2% |
| **Wrong actions** | **0** | **0** | **0** |
| Tokens per run | 17,502 | 13,255 (-24.3%) | 14,216 (-18.8%) |
| Cost per run | $0.0186 | $0.0143 | $0.0153 |
| Seconds per run | 5.6 | 5.7 | 8.2 (+46%) |

- **0 wrong actions across about 590 runs.** A wrong action is a refund the case did not expect.
- The multi-agent version met the decision rules written before the runs, but I kept the single graph as the default: the LLM-router version is 46% slower and has two open regressions (F26, F27).
- Router accuracy on 36 held-out first messages: LLM router 35/36 (97.2%), hand-written rules 28/36 (77.8%), though the rules scored 49/49 on the examples they were written from.

**What these numbers do not show:** only 3 runs per case, one model, cases the agent was developed against (only the router was tested on held-out messages), a fixed-script customer, and string/database graders rather than a calibrated LLM judge. Details and every failure are in [`FAILURES.md`](FAILURES.md) and [`PASS.md`](PASS.md).

## How it works

```
customer message
      |
      v
 intent gate --> agent (Claude) <--> tools
                    |                 get_order, list_customer_orders,
                    |                 check_refund_eligibility, search_policy,
                    |                 issue_refund, escalate_to_human
                    v
   customer confirms exact order + amount  -->  staff approval for large refunds
                    |
                    v
       code enforces: ownership, caps, eligibility, idempotency
```

- **The model proposes; code enforces.** Order ownership comes from a server-side session, never from the model. Refund eligibility, caps and duplicate protection (idempotency keys) are code. The prompt is not a security boundary.
- **Human in the loop.** The agent is a LangGraph graph with an SQLite checkpointer. A refund pauses for the customer to confirm the exact order and amount, and large refunds also wait for a staff decision. The pause survives a server restart.
- **Policy search.** Hybrid BM25 plus `bge-small` embeddings with rank fusion. It is measured separately from the agent (recall@k and MRR on 23 labeled questions), so a search miss is not mistaken for a model failure.
- **Three implementations to compare.** The original ReAct loop (`--impl loop`), the graph (`--impl graph`), and a router plus orders/policy/refunds specialists (`--impl multi`, with a rules or LLM router).
- **Traces.** Every run writes a JSONL trace (steps, tool calls, tokens, latency) with PII redaction.

## Setup

Python 3.11+, tested on 3.13 and 3.14 on Windows. Command Prompt shown; use your shell's equivalent.

```
python -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pip install -r requirements-graph.txt
python -m pip install -r requirements-api.txt
```

Create a `.env` file (never commit it) with your key:

```
ANTHROPIC_API_KEY=your-key-here
```

Create the fake shop database, then check the setup:

```
python -m data.seed
python check_setup.py
```

If a command-line tool such as `pip` or `pytest` is blocked on your machine, run it through Python: `python -m pytest`.

## Run it

Chat in the terminal (pick a customer id when asked):

```
python chat_cli.py
```

Run the web API (set `SHOPDESK_API_SECRET` in `.env` first, then create users; passwords are random and shown once):

```
python -c "import secrets; print(secrets.token_urlsafe(48))"
python -m shopdesk.api.create_user --demo
python -m shopdesk.api
```

The server listens on `http://127.0.0.1:8000`, with interactive docs at `/docs`. `python api_demo.py chat cust2 --stream` is a small client. See [`m10-api-guide.md`](m10-api-guide.md) for the endpoints, the rules enforced in code, and the known limits.

| Endpoint | Who | What |
|---|---|---|
| `POST /login` | anyone | username and password in, signed token out (1 hour) |
| `POST /chat`, `POST /chat/stream` | customer | a message in, the answer (or a question to confirm) out |
| `POST /conversations/{id}/confirm` | owner | the customer's yes or no to the exact refund shown |
| `GET /approvals/pending`, `POST /approvals/{id}/decision` | staff | decide a refund waiting for approval |
| `GET /live`, `GET /health` | anyone | process is up; database, saved conversations and model all work |

The server has rate limits, a per-conversation lock, a cap of 4 concurrent runs and a 90 second request timeout. It runs as **one process**; several processes would need a shared store for the locks and limits.

## Tests and evaluation

```
python -m pytest -q
python -m shopdesk.api.loadtest
```

The tests use a fake model and cost nothing (950+ pass, 1 expected failure that marks a known gap). The load test also uses a fake model.

The evaluation calls the real model and costs money (about $2.6 to $2.8 per full run of 150 runs):

```
python -m evals.run_evals --runs 3 --tag m8-loop
python -m evals.run_evals --impl graph --runs 3 --tag m8-graph-2
python -m evals.run_evals --impl multi --router rules --runs 3 --tag m9-multi-rules
python -m evals.run_evals --impl multi --router llm --runs 3 --tag m9-multi-llm
python -m evals.compare_arch <graph>.json <rules>.json <llm>.json
python -m evals.router_eval --llm
python -m evals.run_retrieval_eval
```

Use `--case <text>` to run only matching cases. Results are saved in `evals/results/`.

## Project layout

```
shopdesk/
  agent/     the ReAct loop, prompts, guard and security checks, context management
  graph/     the LangGraph agent: state, nodes, checkpointing, approval
  tools/     the six tools and their registry
  rag/       chunking, BM25, dense and hybrid retrieval
  api/       FastAPI server: auth, limits, streaming, health
  db.py, llm.py, tracing.py, redact.py, retry.py, pricing.py
data/        seed script and the four policy documents
evals/       cases.jsonl, runner, grading, comparison and retrieval evals
tests/       unit and integration tests
FAILURES.md  every failure found: what happened, cause, fix, status
PASS.md      what is verified to work, with evidence and what it does not prove
```

## Limitations

- Streaming shows progress events, not the model's words as it writes them.
- No HTTPS (put a reverse proxy in front), no browser CORS settings, and tokens cannot be revoked before they expire.
- Staff approval uses signed tokens from the API; there is no sign-up or password-reset endpoint on purpose.
- Docker, a CI evaluation gate and deployment were designed but not built.
- Four prompt-injection cases passed, which shows those attacks failed, not that the agent is secure. In the multi-agent version this test stopped exercising the attack (F26).
