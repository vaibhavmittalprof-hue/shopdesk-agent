# Module 10: the ShopDesk web server

## Install and check (Command Prompt, venv active, in the project folder, one command at a time)

```
python update_m10.py
pip install -r requirements-api.txt
python -m pytest -q --tb=line
python -m shopdesk.api.loadtest
```

Expected: about 950 passed, 1 xfailed (your 904 plus 46 new). The load test uses a fake model and costs nothing.

## Try it for real (a few cents)

1. Make a secret and add the line to `.env` (never commit `.env`):
   `python -c "import secrets; print(secrets.token_urlsafe(48))"` then add `SHOPDESK_API_SECRET=<that text>`
2. Make the users. The passwords are random and shown once: write them down.
   `python -m shopdesk.api.create_user --demo`   (cust1 = customer 1, cust2 = customer 2, cust3 = customer 3, anna = staff)
3. Terminal 1: `python -m shopdesk.api`   (http://127.0.0.1:8000, interactive docs at /docs)
4. Terminal 2 (customer): `python api_demo.py chat cust2 --stream`
   Try: `I would like a refund of $20 on order 1001, I am keeping the shirt`  then answer `yes`.
5. For the staff path use customer 1's laptop: `python api_demo.py chat cust1` and ask for a full refund of order 1010, say yes,
   then in Terminal 3: `python api_demo.py staff anna` and approve it.

## What it is

| Endpoint | Who | What |
|---|---|---|
| POST /login | anyone | username and password in, signed token out (1 hour) |
| POST /chat | customer | a message in, the answer (or a question to confirm) out |
| POST /chat/stream | customer | the same, as progress events: started, thinking, tool, approval, done |
| GET /conversations/{id} | owner | where it stands; shows the question again if one is waiting |
| POST /conversations/{id}/confirm | owner | the customer's yes or no to the exact refund shown |
| GET /approvals/pending | staff | refunds waiting for approval |
| POST /approvals/{id}/decision | staff | approve or decline; the approver is recorded as staff:name |
| GET /live | anyone | the process is up |
| GET /health | anyone | database, saved-conversations file and model all work (503 if not) |

## Rules enforced in code

- Role and customer id come from the signed token, never from the request body.
- Someone else's conversation answers 404, exactly like one that does not exist.
- A yes or no can carry the order and amount the person looked at; if the waiting question differs, it is refused (409).
- Two staff members cannot both decide the same approval (the first claim wins); a failed decision goes back to the queue.
- One run per conversation at a time (409), at most 4 runs at once (extra requests wait 2 s, then 503 with Retry-After), 20 requests a minute per user (429), 5 sign-in tries a minute per address and name (429), 90 s per request (504).
- A request that timed out keeps its slot and its conversation locked until the run really ends, so a slow run is never doubled up.
- Error messages never include the underlying exception text.

## Known limits (say these out loud in an interview)

- Streaming shows progress, not the model's words as it writes them: the agent loop makes whole (non-streaming) model calls. True token streaming needs the model call and the graph's agent step changed to stream.
- One server process. The locks, slot counter and rate limits live in memory; several processes would need a shared store such as Redis. The saved conversations are already in a shared file.
- No HTTPS (put a reverse proxy in front), no browser CORS settings, no way to revoke a token before it expires (1 hour), and the address used for the sign-in limit is the proxy's address if one is in front.
- Customer passwords are checked against api_users; there is no sign-up or password-reset endpoint on purpose (create_user does it).

## Interview questions this answers

- "How do you serve an agent?" A sync agent behind an async server: blocking work runs in a bounded thread pool, with a slot count, a queue wait and a request timeout.
- "How do you handle a human approval that takes hours?" The graph pauses and is saved; the staff queue is a table; the decision resumes it, even after a restart (tested).
- "How do you stop one user, or one bug, from taking the server down?" Rate limit per user, cap on concurrent runs, per-conversation lock, timeouts, and 503/429 with Retry-After instead of hanging.
- "What does your health check check?" Database, the saved-conversations file and the model client (a free token-count call, cached 30 s), with a separate cheap /live for restarts.
- "How do you know it holds up?" 46 tests with a fake model, a restart test, and a load test on a real server: 30 clients on 2 slots gave 120 successes, 70 polite busy answers that the clients retried, 0 server errors, no mixed-up conversations.
