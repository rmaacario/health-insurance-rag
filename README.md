# Health insurance assistant

Upload the PDF of a health plan and ask questions about costs, coverage and exclusions. The assistant answers from the document and shows the passages it used.

![The assistant answers when the emergency room fee is waived and highlights the sentence in the plan](docs/answer.png)

*A real answer about the sample plan. This one was written by NVIDIA Nemotron 3.5 Lightning, through OpenRouter.*

Built with Python, FastAPI, LangChain and FAISS. It works with OpenAI and Google Gemini models.

## How it works

1. **Read the PDF.** PyMuPDF extracts the text, and font sizes are used to find the headings.
2. **Split it.** Sections are split by heading, then by sentence, into chunks of up to 1,000 characters with up to 200 characters of overlap. A single sentence longer than the limit stays whole.
3. **Search.** Passages are embedded with all-MiniLM-L6-v2 and stored in FAISS. The search uses maximal marginal relevance, to avoid returning five versions of the same passage.
4. **Answer.** The model (GPT-4o-mini by default) is told to use only those passages, and to say when the answer is not there.
5. **Show the source.** The page lists the passages under the answer and highlights the sentence closest to it, measured by embedding similarity.

## Run it

You need Python 3.12 and an API key from OpenAI or Google.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # add your OPENAI_API_KEY
uvicorn app.main:app
```

Open http://localhost:8000 and click **Try the sample plan**. It loads `examples/plan.pdf`, a made-up plan. You can also upload your own PDF.

### Use Gemini

Create a key in [Google AI Studio](https://aistudio.google.com/apikey) and put this in `.env`:

```bash
LLM_MODEL=gemini-3.5-flash-lite
GEMINI_API_KEY=your-gemini-key
```

Any model name that starts with `gemini-` goes to Google. On the free tier, Google may use what you send to improve its products, so use the sample plan and not a real one.

### Use another service

The app also works with services that follow the OpenAI API. OpenRouter, for example, has free models. Put this in `.env`:

```bash
OPENAI_API_KEY=your-openrouter-key
OPENAI_BASE_URL=https://openrouter.ai/api/v1
LLM_MODEL=nvidia/nemotron-3.5-lightning:free
```

Free models have usage limits and are sometimes busy.

## Test and evaluate

```bash
pip install -r requirements-dev.txt
pytest
python -m app.evaluate examples/plan.pdf examples/questions.jsonl
```

The tests use a fake model, so they need no API key. The evaluation calls the model in `LLM_MODEL` and prints each answer with two scores:

- **Accuracy:** how similar the answer is to the expected one.
- **Groundedness:** the share of answer sentences that are close to a sentence in the retrieved passages.

Both use embedding similarity, which can miss a wrong number in an otherwise correct sentence. A correct "I don't have enough information" also gets 0 for groundedness, because no passage says that.

To compare models on the same questions and passages, add their names:

```bash
python -m app.evaluate examples/plan.pdf examples/questions.jsonl gpt-4o-mini gemini-3.5-flash-lite
```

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
