# Air Refund AI

Tells a Delta passenger whether they may be owed a refund for a cancelled or changed flight, and cites the DOT or Delta rule behind the answer.

The passenger describes the problem in plain words. Groq turns that into a form, the passenger checks it, and an agent researches the policies and calls a rules tool. The AI explains the result, but it cannot change it.

The Ask tab is a conversational chat: it answers the current question first, keeps follow-up context, and lists expandable DOT and Delta source sections below the answer.

## Run it

You need Python 3.11 or newer and a free key from https://console.groq.com/keys.

**Windows (VS Code terminal, PowerShell)**

```powershell
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env
.venv\Scripts\python -m streamlit run app.py
```

**Mac or Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
.venv/bin/python -m streamlit run app.py
```

Paste your key into `.env` after `GROQ_API_KEY=` before starting the app. The first start downloads a small embedding model. Without a key, the form and rules still work. If the embedding download fails, search falls back to keywords.

## How it works

```mermaid
flowchart LR
    A[Passenger's story] --> B[LLM fills in the form] --> C[Passenger confirms] --> D[Input guardrail]
    D --> E[Agent] <--> F[Tools: policy search, refund rules]
    E --> G[Assessment] --> H[LLM explanation] --> I{Output guardrail}
    I -- pass --> J[Result with sources]
    I -- fail, retry once --> H
    I -- fails again --> K[Standard text] --> J
```

| Concept | Where |
|---|---|
| Structured output, prompt engineering | `air_refund/llm.py`, `prompts.py` |
| Embeddings, FAISS, BM25, rank fusion | `air_refund/rag.py` |
| Agent, tool calling, LangGraph | `air_refund/graph.py` |
| Guardrails: masking, injection, citations, numbers | `air_refund/guardrails.py` |
| Refund decision | `air_refund/rules.py` |
| Evaluation | `evaluation/` |
| Interface | `app.py` |

## Test and evaluate

Use the same Python as above (`.venv\Scripts\python` or `.venv/bin/python`).

```bash
python -m pytest
python -m evaluation.run_eval
```

The tests need no key. The evaluation measures retrieval, then compares the LLM deciding alone with the rules engine on 30 cases. It takes about 10 minutes because it waits between calls to respect free-tier limits. The rules engine was written alongside these cases, so its score shows it matches them, not how it would do on unseen ones.

## Deploy free

1. Push this folder to a GitHub repository. `.env` is ignored, so your key stays private.
2. On https://share.streamlit.io, create an app from the repository with `app.py` as the main file.
3. In the app's secrets, add `GROQ_API_KEY = "your-key"`.

A public app spends your Groq quota, and there is no login or per-user rate limit yet.

## Limits

- `data/policies/` holds short summaries in our own words, not the full legal text. Each file has its source link and the date it was checked. Check them again before relying on them, and update `rules.py` if a rule changes.
- It covers Delta and U.S. rules only, and does not work out refund amounts or baggage claims.
- The injection check is a pattern list and will miss some attacks. The main protection is that the LLM has no way to change the decision.
- It gives a preliminary check, not legal advice.

To add a policy, create a file in `data/policies/` using the same layout. Every section needs a unique `[ID]`.

## Policy source monitoring

The app never applies scraped text automatically. To create an initial source snapshot and check for later changes:

```bash
python -m air_refund.policy_updates
```

This checks `robots.txt`, fetches each official source URL, normalizes visible text, and compares it with a local SHA-256 snapshot.

- `baseline`: the approved baseline snapshot was created
- `unchanged`: the source matches the baseline
- `changed`: review the candidate file in `data/policy_updates/`
- `blocked` or `error`: no content was accepted

Changes must be reviewed by a person. Update the policy summaries and `air_refund/rules.py` together, add tests, and then replace the baseline snapshot only after review.

### Automatic notifications

The GitHub Actions workflow [policy-monitor.yml](.github/workflows/policy-monitor.yml) checks the official sources every Monday and whenever it is run manually.

When a source changes, the workflow:

- Uploads the source report and candidate text as a workflow artifact
- Opens one GitHub issue for human review
- Does not update the live policy summaries or refund rules
