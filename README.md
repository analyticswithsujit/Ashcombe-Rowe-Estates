# Ashcombe & Rowe lead qualification chatbot

A chatbot that qualifies buyers and sellers by following the supplied flowchart exactly,
answers company questions from the FAQ, and saves qualified leads for the sales team.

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
python -m pytest -q             # tests (no key or network needed)
python -m eval.run_eval         # flowchart, language and FAQ cases; writes eval/results.md
python -m eval.redteam          # hostile inputs
python -m eval.make_transcripts # sample conversations in transcripts/
```
On a free tier add `--delay 5` to the eval commands.

## Models
Set in `.env`; no code change is needed.
`LLM_PROVIDER`: gemini, openai, groq, openrouter, cerebras, mistral, ollama.
The chat model must support tool calling.
Embeddings: gemini, openai, openrouter, mistral, ollama.

**Tested with:** Gemini, `gemini-3.5-flash-lite` and `gemini-embedding-001`.
Other providers are supported by the code but were not tested.

## Architecture
```mermaid
flowchart LR
    U[Visitor] --> G[guard]
    G --> S[side questions] --> C[collect]
    C --> N[name / buy or sell]
    C --> A[lane A new-build]
    C --> B[lane B resale]
    C --> P[lane C property]
    C --> D[lane D seller]
    A & B & P & D -->|qualified| E[contact and save lead]
    S <--> F[(FAQ search)]
    S <--> H[(property file)]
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
| `app.py` | Streamlit web chat; screen only, no business logic |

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
- Postgres or Redis checkpointer, and a database or CRM for leads.
- Access control, encryption and a retention period for lead data (UK GDPR), with consent wording.
- Rate limiting per visitor, and bot protection.
- Tracing with phone and email redacted before anything leaves the service.
- Eval and hostile tests in CI, run again when the model changes.
- Fallback model provider, timeouts and alerting.
