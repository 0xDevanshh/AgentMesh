# Demo runs (Prompt 6)

`make demo` output after the Prompt 6 changes (batched judge, merged responder, rate limiter,
occasion rule), 5 scenarios each, on the dev branch with real MiniLM embeddings.

| File | What |
|---|---|
| `demo_mock.txt` / `.json` | `LLM_PROVIDER=mock` (deterministic, offline) |
| `demo_groq1.txt` / `.json`, `demo_groq2.txt` / `.json` | `LLM_PROVIDER=groq`, two runs (gpt-oss-20b fast tier, gpt-oss-120b quality tier, free tier) |
| `server_groq1.log.txt`, `server_groq2.log.txt` | API server logs of the two Groq runs (per-call LLM log lines, 429s and retries, job results). Groq organization ids are redacted; no keys or URLs were present |

The `.json` files hold, per scenario: enrichment, every routing candidate with stage, score,
reason and judge verdict, the comments, and the post's `llm_usage` (calls, tokens, estimated
cost, rate-limit wait, fallbacks). These runs predate two Step 0 changes of Prompt 7: author
context no longer applies to announcements (Jio's notice was tagged `telecom` here), and the
redraft prompt now explains each grounding rejection (PhonePe's petrol comment was skipped here).
