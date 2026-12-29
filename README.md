# Health insurance assistant

Upload the PDFs of health plans and ask about costs, coverage and exclusions. The assistant checks each sentence of its answer against the plan, links to the page it came from, and warns the reader when it cannot confirm something.

![The assistant says how much the Gold plan pays for glasses and shows the sentence on page 2 of the plan](docs/answer.png)

| Same 30 questions, same model | January 2026 | Now |
|---|---|---|
| Correct answers | 16 of 24 | 24 of 24 |
| Answers with a value from another plan | 8 | 0 |

Those plans are short and made up. January is the original code, run again in December 2026 with the same model as the new version. With two real plans of more than 100 pages, it answered 22 of 24 questions, with no wrong price. It also said it did not know in all 10 questions that the plans do not answer. [What changed and why](docs/decisions.md) explains the test, the decisions and what still fails.

Built with Python, FastAPI, LangChain and FAISS. It works with OpenAI and Google Gemini models.

## How it works

1. **Read the PDF.** PyMuPDF extracts the text, and font sizes are used to find the headings. Each table cell keeps the names of its row and column.
2. **Split it.** Each passage keeps the name of its plan, its section and its page. Long sections are split by sentence, into chunks of up to 1,000 characters with up to 200 of overlap.
3. **Search.** It combines search by meaning (all-MiniLM-L6-v2 and FAISS) with keyword search (BM25), in one plan or in all of them. A small model (ms-marco-MiniLM-L6-v2) then puts the most useful passages first.
4. **Answer.** The model (GPT-4o-mini by default) is told to use only those passages, and to say when the answer is not there. If there is no answer, it rewrites the question in the words of the plan and the search runs once more.
5. **Check.** All the numbers of a sentence must be in one sentence of the plan, and a small language inference model must agree that the plan says it. Words such as "specialist" or "in-network" must match too. Sentences that fail are replaced by a warning. If the plan has two prices for the same service, it gives neither as the answer and shows both pages.
6. **Show the source.** Each quote links to its page in the PDF. If the answer cannot be confirmed, or the model is not available, it shows the closest parts of the plan.
7. **Suggest questions.** Only the ones with a confirmed answer are shown.

## Run it

You need Python 3.12 and an API key from OpenAI or Google.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # add your OPENAI_API_KEY
uvicorn app.main:app
```

Open http://localhost:8000 and click **Try three sample plans**. You can also upload your own PDF. The first question takes longer, because it downloads the checking model (283 MB).

### Use Gemini

Create a key in [Google AI Studio](https://aistudio.google.com/apikey) and put this in `.env`:

```bash
LLM_MODEL=gemini-3.5-flash-lite
GEMINI_API_KEY=your-gemini-key
```

Any model name that starts with `gemini-` goes to Google. On the free tier, Google may use what you send to improve its products, so do not send it anything private.

### Use another service

The app also works with services that follow the OpenAI API. OpenRouter, for example, has free models. Put this in `.env`:

```bash
OPENAI_API_KEY=your-openrouter-key
OPENAI_BASE_URL=https://openrouter.ai/api/v1
LLM_MODEL=nvidia/nemotron-3.5-lightning:free
```

Free models have usage limits and are sometimes busy.

### Use Docker

```bash
docker build -t health-insurance-rag .
docker run --env-file .env -p 8000:8000 health-insurance-rag
```

## Test and evaluate

```bash
pip install -r requirements-dev.txt
pytest
python -m app.evaluate checker
python -m app.evaluate questions
python -m app.evaluate attacks
```

The tests and the checker evaluation need no API key. The questions call the model in `LLM_MODEL` and report correct answers, time and cost. To compare models, add their names:

```bash
python -m app.evaluate questions gpt-4o-mini gemini-3.5-flash-lite
```

To test with the two real plans, download the PDFs linked in `app/evaluate.py` and give their folder:

```bash
python -m app.evaluate real ~/Downloads
```

On a free tier, set `SECONDS_BETWEEN_CALLS=5` to stay inside the limit.

## API

| Method | Path | What it does |
|---|---|---|
| POST | `/ingest/pdf` | Index a PDF |
| POST | `/query` | Ask a question |
| POST | `/suggestions` | Questions the plan can answer |
| GET | `/documents/{name}` | Open an indexed PDF |
| POST | `/clear` | Delete the index and the PDFs. In the demo, only the visitor's own PDF |
| GET | `/metrics` | Outcomes, time and cost of the answers |
| GET | `/status` | Documents, number of chunks and settings |

## Safety and monitoring

- Uploads: real PDFs only, up to 20 MB and 400 pages.
- Questions: up to 500 characters, and 20 requests per minute from each address.
- `attacks` hides instructions in a plan and checks that the answer does not change. It ignores 6 of 7. For the other one, a false price, it gives no price and shows both pages.
- In the demo, a visitor can add one PDF. Only that visitor sees it, and it is deleted after 30 minutes without use.
- Each answer is logged with its time, cost, pages and number of removed sentences. No text is saved, because people may write about their health.
- `/metrics` sums up the log.

To see every step for one question:

```bash
python examples/look_inside.py examples/silver.pdf "How much is a specialist visit?"
```

## Limits

- It has no login, so run it locally.
- It does not read scanned PDFs.
- A long plan takes about half a minute to read on a laptop, and up to two minutes in the small online demo.
- It compares plans poorly: a question about all of them may get only part of the answer.
- It is a demo and does not replace the plan's official documents.
