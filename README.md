# Health insurance assistant

Upload the PDF of a health plan and ask questions about costs, coverage and exclusions. The assistant answers from the document and shows the passages it used.

![A plan loaded in the assistant, with suggested questions](docs/plan-loaded.png)

Built with Python, FastAPI, LangChain, FAISS and GPT-4o-mini.

## How it works

1. **Read the PDF.** PyMuPDF extracts the text, and font sizes are used to find the headings.
2. **Split it.** Sections are split by heading, then by sentence, into chunks of up to 1,000 characters with up to 200 characters of overlap. A single sentence longer than the limit stays whole.
3. **Search.** Passages are embedded with all-MiniLM-L6-v2 and stored in FAISS. The search uses maximal marginal relevance, to avoid returning five versions of the same passage.
4. **Answer.** GPT-4o-mini is told to use only those passages, and to say when the answer is not there.
5. **Show the source.** The page lists the passages under the answer and highlights the sentence closest to it, measured by embedding similarity.

## Run it

You need Python 3.12 and an OpenAI API key.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # add your OPENAI_API_KEY
uvicorn app.main:app
```

Open http://localhost:8000 and click **Try the sample plan**. It loads `examples/plan.pdf`, a made-up plan. You can also upload your own PDF.

## Test and evaluate

```bash
pip install -r requirements-dev.txt
pytest
python -m app.evaluate examples/plan.pdf examples/questions.jsonl
```

The tests use a fake model, so they need no API key. The evaluation calls OpenAI and prints two scores for each question:

- **Accuracy:** how similar the answer is to the expected one.
- **Groundedness:** the share of answer sentences that are close to a sentence in the retrieved passages.

Both use embedding similarity, which can miss a wrong number in an otherwise correct sentence. A correct "I don't have enough information" also gets 0 for groundedness, because no passage says that.

## API

| Method | Path | What it does |
|---|---|---|
| POST | `/ingest/pdf` | Index a PDF |
| POST | `/query` | Ask a question |
| POST | `/clear` | Delete the index |
| GET | `/status` | Documents, number of chunks and settings |

## Limits

- It has no login, so run it locally.
- It does not read scanned PDFs or preserve table layouts.
- It is a demo and does not replace the plan's official documents.
