"""FastAPI app: upload PDFs, ask questions, see the sources."""
import logging
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app import config
from app.assistant import Assistant
from app.chunker import chunk_markdown
from app.pdf import pdf_to_markdown
from app.store import VectorStore

logger = logging.getLogger("uvicorn.error")
app = FastAPI(title="Health Insurance Assistant")
store = VectorStore()
assistant = Assistant(store)


class Question(BaseModel):
    question: str


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/sample.pdf", include_in_schema=False)
def sample():
    return FileResponse(Path(__file__).parent.parent / "examples" / "plan.pdf")


@app.get("/status")
def status():
    return {
        "documents": store.sources(),
        "chunks_indexed": store.count(),
        "chunk_size": config.CHUNK_SIZE,
        "retrieval_k": config.RETRIEVAL_K,
        "llm_status": config.LLM_MODEL,
    }


@app.post("/ingest/pdf")
def ingest(file: UploadFile = File(...)):
    name = Path(file.filename or "").name
    if not name.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "upload.pdf"
        path.write_bytes(file.file.read())
        try:
            text = pdf_to_markdown(str(path))
        except Exception:
            logger.exception("Could not read %s", name)
            raise HTTPException(400, "Could not read this PDF")
    chunks = chunk_markdown(text, source=name)
    if not chunks:
        raise HTTPException(400, "This PDF has no readable text")
    store.add(chunks)
    return {"filename": name, "chunks_added": len(chunks), "total_chunks": store.count()}


@app.post("/query")
def query(body: Question):
    if not body.question.strip():
        raise HTTPException(400, "Question cannot be empty")
    if store.count() == 0:
        raise HTTPException(400, "No documents indexed. Upload a PDF first.")
    try:
        return assistant.ask(body.question)
    except Exception:
        logger.exception("Query failed")
        raise HTTPException(502, "The language model request failed. Check the API key of the model you chose.")


@app.post("/clear")
def clear():
    store.clear()
    return {"status": "cleared"}
