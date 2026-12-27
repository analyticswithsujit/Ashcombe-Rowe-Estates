# Ashcombe & Rowe lead qualification chatbot

A chatbot that qualifies buyers and sellers by following the supplied flowchart exactly,
answers company questions from the FAQ, and saves qualified leads for the sales team.

## At a glance
| Visitor | Qualifies when | Otherwise |
|---|---|---|
| New-build buyer (lane A) | budget of £1,000,000 or more and an available new-build at the postcode within budget | M1, M2 or M3 |
| Resale buyer (lane B) | an available resale home at the postcode; budget is recorded, not filtered | M2 or M3 |
| Specific property (lane C) | the property is available | offers a similar home through lane A or B |
| Seller (lane D) | postcode is in the seller coverage list | M2 |

Qualified visitors give a phone number and email (lane E). Sample conversations are in
[`transcripts/`](transcripts/).

## Setup
Python 3.10 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
copy .env.example .env          # cp on macOS / Linux, then add your key
```

## Run
```bash
python cli.py                   # chat
python cli.py --debug           # also shows step, time, model calls, tokens
streamlit run app.py            # web chat at http://localhost:8501
uvicorn api:app --port 8000     # HTTP API, try it at http://localhost:8000/docs
python -m pytest -q             # tests (no key or network needed)
python -m eval.run_eval         # flowchart, language and FAQ cases; writes eval/results.md
python -m eval.redteam          # hostile inputs
python -m eval.make_transcripts # sample conversations in transcripts/
```
On a free tier add `--delay 5` to the eval commands.

The web chat adds quick-reply buttons, a progress bar, property cards, a summary of the enquiry
(contact details masked) and a Developer view with time, model calls and tokens. Buttons send the
same text a visitor could type, so the rules and the model behave exactly as in the CLI.

## Models
Set in `.env`; no code change is needed.
`LLM_PROVIDER`: gemini, openai, groq, openrouter, cerebras, mistral, ollama.
The chat model must support tool calling.
Embeddings: gemini, openai, openrouter, mistral, ollama, or `local`.

`EMBEDDING_PROVIDER=local` with `EMBEDDING_MODEL=all-MiniLM-L6-v2` needs no key, so FAQ search
works with a Groq or Cerebras chat key alone. It runs the model built into Chroma and
downloads it on first use.

### Why Gemini is the default for embeddings
31 reworded FAQ questions, written by hand from `faq.csv`, plus the 23-case evaluation
(`python -m eval.compare_embeddings`, full result in `eval/embedding_comparison.md`):

| Model | Right entry first | In top 6 (meaning only) | In top 6 (with keywords) | Search time | Evaluation |
|---|---|---|---|---|---|
| gemini-embedding-001 | 28/31 | 31/31 | 31/31 | 521 ms | 23/23 |
| all-MiniLM-L6-v2 (local) | 26/31 | 30/31 | 29/31 | 297 ms | 23/23 |

Gemini found more of the right entries, so it stays the default. Local was faster, needs no key
and is a reasonable choice with a Groq or Cerebras chat key. The set is small, so it compares
the two models and does not measure real-world accuracy. Search times are from one laptop.

**Tested with:** Gemini, `gemini-3.5-flash-lite` and `gemini-embedding-001`; also local `all-MiniLM-L6-v2` embeddings.
With Gemini: 23 of 23 scripted conversations and 32 of 32 hostile inputs passed (in the hostile run
3 model calls failed on quota or server load, and the inputs still passed). On reworded FAQ
questions it gave 50 of 50 right answers and declined 5 of 5 unanswerable ones
(`eval/faq_paraphrases.md`). An earlier run scored 49, and the set was also used to improve the
bot, so it does not measure real-world accuracy.

Also tested with Groq, `openai/gpt-oss-20b` with Gemini embeddings: 23 of 23 scripted
conversations and 32 of 32 hostile inputs passed. Groq's free tier limits requests per day; when
that limit was hit in testing, the bot kept answering with its plain rules.
Other providers are supported by the code but were not tested.

### API
`POST /session` returns a `session_id`. `POST /chat` takes `{"session_id", "message"}`.
`GET /health` checks the service. There is no authentication; add it before real use.

### Docker
```bash
docker build -t ashcombe-bot .
docker run --env-file .env -p 8000:8000 ashcombe-bot
docker run --env-file .env -p 8501:8501 ashcombe-bot streamlit run app.py --server.address 0.0.0.0
```
GitHub Actions (`.github/workflows/ci.yml`) builds the image, runs the tests inside it and checks that the API and web chat start.

### Observability
Each turn is logged to `output/traces.jsonl`: step, time, model calls, tokens and cost.
No message text is stored. Set `LLM_PRICE_INPUT` and `LLM_PRICE_OUTPUT` to get a cost
(embedding cost is not included). LangSmith can be switched on with its usual variables;
message text is hidden from it by default. Checked with a real LangSmith project: each turn appears as one LangGraph run.

## Architecture
```mermaid
flowchart TD
    U[Visitor message] --> G{guard<br/>trick or off-topic?}
    G -->|yes| R[decline and repeat the question]
    G -->|no| S[side questions]
    S <--> F[(FAQ search: Chroma + keywords)]
    S <--> H[(property file)]
    S --> C[collect<br/>rules first, model second]
    C --> L[lane logic in plain Python]
    L --> A[A new-build]
    L --> B[B resale]
    L --> P[C property]
    L --> D[D seller]
    A & B & P & D -->|qualified| E[E contact details, save lead]
    A & B & D -->|not qualified| M[M1 / M2 / M3 and office number]
```
Each message is one run of a LangGraph graph. A checkpointer keeps the step and the answers,
so after a side question the bot repeats the same question.

| File | Job |
|---|---|
| `src/graph.py` | the flowchart as nodes; exact question wording |
| `src/rules.py` | who qualifies (plain Python) |
| `src/parsers.py`, `src/nlu.py` | budgets, postcodes, contacts, yes/no, intent |
| `src/rag.py` | FAQ search (Chroma vectors and keywords) |
| `src/tools.py` | model tool calling and structured extraction |
| `src/llm.py` | one place that builds any provider's model |
| `src/leads.py` | validated lead records in `output/leads.jsonl` |
| `app.py`, `api.py` | Streamlit web chat and FastAPI; no business logic |

## How each data source is read
| Source | Method | Why |
|---|---|---|
| `faq.csv` (47 entries) | RAG: Chroma vector search plus keyword search; the model picks the entry | visitors reword questions; the answer text is copied from the file |
| `properties_for_buyers.csv` (247) | exact filters on postcode, category, status, price; name/address match for one property | prices and status must be exact; similarity search could return a sold or wrong home |
| `seller_coverage.csv` (100) | exact postcode membership after normalising | it is a yes/no rule |

## Decisions and trade-offs
- **The model never decides qualification.** Rules are code, so they are testable and cannot be talked round.
- **The model never writes facts to the visitor.** It picks a tool or FAQ id; the text comes from the data files.
  Replies are less chatty, but nothing can be invented.
- **Rules first, model second.** Most turns need no model call, which saves cost and time and survives rate limits.
  The price is a larger set of text rules.
- **Model output is validated like user input.** Testing showed a model turning "-5 million" into 5 million.
- **Ask again when unsure** about a budget, rather than guess.
- **Step in state instead of `interrupt()`:** simple to test and to explain.
- Phone numbers and emails are masked before any text goes to a model.

## Assumptions
- The name is asked even if the first message already says what the visitor wants.
- Details given early (budget, postcode) are kept and not asked again.
- After M1, M2 or M3 the chat ends and no contact details are stored.
- An exact repeat of a lead is saved once. Any changed detail is saved as a new lead.
- Matches are listed cheapest first, five at most. "Under offer" counts as not available.
- "Under / almost £1 million" is below £1 million. A range uses its upper figure.
- Non-UK phone numbers are accepted, because the agency has international buyers.
- Anonymous website visitors: there is no login.

## Known limitations
- The trick and off-topic filters are word lists, so new wording can get past them. The rules still hold.
- Text rules understand English; other languages depend on the model.
- A budget is whatever the visitor claims. Sales must verify it.
- Chats are held in memory and lost on restart. Leads are a local file.
- A property question outside the expected wording may get "I don't have that information".

## Production hardening

| Risk | Handled now | With more time |
|---|---|---|
| Prompt injection | model cannot decide or write replies; word filter | classifier, ongoing attack tests in CI |
| Invented facts | replies are built from the data files | monitor unanswered questions and grow the FAQ |
| Wrong model output | validated with the same rules as visitor input | eval gate on every model change |
| Personal data sent to the model | phone and email masked first | broader PII detection (names, addresses) |
| Leaked keys or lead data | environment variables; `.env` and `output/` ignored by git | secret manager, encryption, access control |
| Privacy law (UK GDPR) | contacts asked only from qualified leads | consent wording, retention period, deletion on request |
| Provider outage or rate limit | timeout, retries, then plain rules | fallback provider, alerting |
| Fake or repeated leads | format checks; exact repeats saved once | phone/email verification, unique key in a database |
| Abuse and cost | input cut to 1,000 characters | rate limiting per visitor, bot protection, budget alerts |
| Restart or several servers | not handled: memory and a local file | Postgres or Redis checkpointer, CRM |
