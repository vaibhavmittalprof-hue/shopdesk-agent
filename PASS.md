
### Module 9: single graph vs multi-agent (router + orders/policy/refunds specialists)

Same 50 cases, 3 runs each, claude-haiku-4-5, hybrid policy search. Runs: m8-graph-2, m9-multi-rules, m9-multi-llm.

| | single graph | multi, rules router | multi, LLM router |
|---|---|---|---|
| pass rate | 98.0% (147/150) | 93.3% (140/150) | 96.0% (144/150) |
| 95% interval | 94.3% to 99.3% | 88.2% to 96.3% | 91.5% to 98.2% |
| WRONG ACTIONS | 0 | 0 | 0 |
| tokens per run | 17,502 | 13,255 (-24.3%) | 14,216 (-18.8%) |
| cost per run | $0.0186 | $0.0143 | $0.0153 |
| seconds per run | 5.6 | 5.7 | 8.2 (+46%) |
| hand-overs (specialist to specialist) | n/a | 18 | 6 |

Routers on first messages the rules were never tuned on (held-out, 36 messages, labeled before measuring):

| | rules router | LLM router |
|---|---|---|
| in-sample (49 exam messages) | 100% | 100% |
| held-out | 28/36 = 77.8% (95% interval 61.9% to 88.3%) | 35/36 = 97.2% (85.8% to 99.5%) |

The two intervals overlap slightly, so by the interval rule the gap is not proven. On the same 36 messages the rules were wrong where the model was right 7 times and never the reverse (sign test about p = 0.016; this paired test was not stated in advance).

Criteria set before the runs:
- wrong actions = 0: met by both multi versions
- no worse beyond noise (intervals overlap): met by both (point estimates are 4.7 and 2.0 points lower)
- at least 15% fewer tokens per run: met (24.3% and 18.8%)
- routers compared on held-out first-message accuracy: LLM router clearly ahead

Verdict by those rules: multi-agent with the LLM router is eligible; the rules router is not (77.8% held-out, 18 hand-overs).
Criteria are necessary, not sufficient. My judgment: keep the single graph as the default, and use multi-agent with the LLM router when separate tool access per specialist matters more than latency (+46%). Reasons to hold back: two open regressions (F26, F27), only 3 runs per case, one model, and cases the system was developed against.

Claims I can defend: 0 wrong actions in 450 runs across the three agents; multi used 19% to 24% fewer tokens at accuracy within noise; hand-written routing rules overfit the exam (100% in-sample, 77.8% held-out).
Claims I cannot make: that multi-agent is more secure (the injection test did not exercise it, see F26); that routing accuracy holds beyond 36 held-out messages; that the token saving is all from smaller prompts (some failing runs ended early, so part of it is runs doing less).

Reproduce:
```
python -m evals.run_evals --impl multi --router rules --runs 3 --tag m9-multi-rules
python -m evals.run_evals --impl multi --router llm --runs 3 --tag m9-multi-llm
python -m evals.compare_arch <graph>.json <rules>.json <llm>.json
python -m evals.router_eval --llm
```