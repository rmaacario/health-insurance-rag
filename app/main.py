"""FastAPI app: upload PDFs, ask questions, see the sources."""
import logging
import tempfile
import threading
from pathlib import Path
from typing import List, Optional

from fastapi import Cookie, Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from app import config, monitoring
from app.assistant import Assistant
from app.chunker import chunk_plan
from app.limits import count_question, limit_requests, not_in_demo
from app.pdf import page_count, page_image, read_pdf
from app.store import VectorStore
from app.suggestions import Suggester
from app.visitors import COOKIE, Space, Visitors

logger = logging.getLogger("uvicorn.error")
app = FastAPI(title="Health Insurance Assistant")
store = VectorStore()
assistant = Assistant(store)
suggester = Suggester(assistant, can_write=not config.DEMO)
visitors = Visitors()
reading = threading.Lock()
PRIVATE = {"Cache-Control": "private, no-store"}
EXAMPLES = Path(__file__).parent.parent / "examples"


class Question(BaseModel):
    question: str = Field(max_length=config.MAX_QUESTION_LENGTH)
    source: Optional[str] = None  # one PDF, or all of them when empty


class Related(BaseModel):
    source: Optional[str] = None
    after: str = Field("", max_length=config.MAX_QUESTION_LENGTH)
    plans: List[str] = []  # the plans that the answer used


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/samples/{name}", include_in_schema=False)
def sample(name: str):
    if name not in {path.name for path in EXAMPLES.glob("*.pdf")}:
        raise HTTPException(404, "Sample not found")
    return FileResponse(EXAMPLES / name)


def current(visitor: Optional[str] = Cookie(None)) -> Space:
    """The visitor's own space, or the shared plans."""
    return visitors.find(visitor) or Space(store, assistant, suggester)


@app.get("/documents/{name}")
def document(name: str, space: Space = Depends(current)):
    """The original PDF, so a reader can open the page an answer came from."""
    if name not in space.store.sources():
        raise HTTPException(404, "Document not found")
    return FileResponse(
        space.store.documents_path() / name,
        media_type="application/pdf",
        content_disposition_type="inline",
        headers=PRIVATE,
    )


@app.get("/documents/{name}/pages/{number}")
def page(name: str, number: int, quote: str = "", space: Space = Depends(current)):
    """One page as an image, with the quote highlighted."""
    if name not in space.store.sources():
        raise HTTPException(404, "Document not found")
    try:
        image = page_image(str(space.store.documents_path() / name), number, quote)
    except IndexError:
        raise HTTPException(404, "Page not found")
    return Response(image, media_type="image/png", headers=PRIVATE)


@app.get("/health", include_in_schema=False)
def health():
    return {"status": "ok"}


@app.get("/metrics", dependencies=[Depends(not_in_demo)])
def metrics():
    """Totals from the log: outcomes, time, cost and removed sentences."""
    return monitoring.summary()


@app.get("/status")
def status(space: Space = Depends(current)):
    plans = space.store
    return {
        "documents": plans.sources(),
        "titles": plans.titles(),
        "pages": {name: page_count(str(plans.documents_path() / name)) for name in plans.sources()},
        "chunks_indexed": plans.count(),
        "chunk_size": config.CHUNK_SIZE,
        "retrieval_k": config.RETRIEVAL_K,
        "llm_status": config.LLM_MODEL,
        "demo": config.DEMO,
        "own": sorted(space.own),
        "minutes": config.VISITOR_MINUTES,
    }


@app.post("/ingest/pdf", dependencies=[Depends(limit_requests)])
def ingest(request: Request, response: Response, file: UploadFile = File(...), space: Space = Depends(current)):
    name = Path(file.filename or "").name
    if not name.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported")
    content = file.file.read(config.MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if len(content) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"The PDF is larger than {config.MAX_UPLOAD_MB} MB")
    if not content.startswith(b"%PDF-"):
        raise HTTPException(400, "This file is not a PDF")
    if name in space.store.sources():
        raise HTTPException(409, "This PDF is already added")
    if space.own:
        raise HTTPException(409, "You can test one PDF at a time. Remove yours to add another.")
    if not reading.acquire(blocking=False):  # reading is heavy, so one PDF at a time
        raise HTTPException(503, "Another plan is being read. Please try again in a minute.")
    try:
        chunks = read_chunks(name, content)
        if config.DEMO:
            visitor, space = visitors.create(space)
        try:
            space.store.add(chunks)
            space.store.save_pdf(name, content)
        except Exception:
            if config.DEMO:
                visitors.remove(visitor)
            raise
    finally:
        reading.release()
    if config.DEMO:
        space.own.add(name)
        response.set_cookie(COOKIE, visitor, httponly=True, samesite="lax", secure=request.url.scheme == "https")
    return {"filename": name, "chunks_added": len(chunks), "total_chunks": space.store.count()}


def read_chunks(name: str, content: bytes) -> list:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "upload.pdf"
        path.write_bytes(content)
        try:
            pages = page_count(str(path))
            plan = read_pdf(str(path), name) if pages <= config.MAX_PAGES else None
        except Exception:
            logger.exception("Could not read a PDF")
            raise HTTPException(400, "Could not read this PDF")
    if plan is None:
        raise HTTPException(413, f"The PDF has more than {config.MAX_PAGES} pages")
    chunks = chunk_plan(plan, source=name)
    if not chunks:
        raise HTTPException(400, "This PDF has no readable text")
    return chunks


@app.post("/query", dependencies=[Depends(limit_requests)])
def query(body: Question, space: Space = Depends(current)):
    if not body.question.strip():
        raise HTTPException(400, "Question cannot be empty")
    if space.store.count() == 0:
        raise HTTPException(400, "No documents indexed. Upload a PDF first.")
    if body.source and body.source not in space.store.sources():
        raise HTTPException(404, "This plan is not here anymore. Please add it again.")
    result = space.suggester.saved_answer(body.question, body.source)
    if not result:
        try:
            result = space.assistant.ask(body.question, body.source) if count_question() else None
        except Exception:
            logger.exception("The model failed")
        result = result or space.assistant.passages(body.question, body.source)
    monitoring.record(result, frozenset(space.own))
    return result


@app.post("/suggestions", dependencies=[Depends(limit_requests)])
def suggestions(body: Related, space: Space = Depends(current)):
    """Questions with a confirmed answer: about a plan, or related to the question in `after`.

    A POST, because servers log addresses and a question may be about somebody's health.
    """
    try:
        found = (
            space.suggester.after(body.after, body.source, body.plans)
            if body.after
            else space.suggester.for_plan(body.source)
        )
    except Exception:  # suggestions are optional, so a busy model must not break the page
        logger.exception("Suggestions failed")
        found = []
    return {"questions": found}


@app.post("/clear")
def clear(response: Response, visitor: Optional[str] = Cookie(None)):
    """Delete the plans. In the demo, only the visitor's own."""
    if config.DEMO:
        visitors.remove(visitor)
        response.delete_cookie(COOKIE)
    else:
        store.clear()
    return {"status": "cleared"}
