import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.messages import AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

import app.main as main
from app import config, evaluate
from app.assistant import NO_ANSWER, Assistant
from app.chunker import chunk_markdown, split_sentences
from app.llm import build_llm
from app.pdf import pdf_to_markdown
from app.store import VectorStore

PLAN = "examples/plan.pdf"


class FakeLLM:
    def invoke(self, prompt):
        self.prompt = prompt
        return AIMessage(" $1,500 per family. ")


@pytest.fixture
def client(tmp_path, monkeypatch):
    store = VectorStore(str(tmp_path / "index"), DeterministicFakeEmbedding(size=32))
    monkeypatch.setattr(main, "store", store)
    monkeypatch.setattr(main, "assistant", Assistant(store, FakeLLM()))
    return TestClient(main.app)


def test_headings_come_from_font_size():
    text = pdf_to_markdown(PLAN)
    assert "# Deductible" in text and "# Exclusions" in text
    assert "\nThe plan does not cover cosmetic surgery" in text


def test_long_text_respects_size_and_overlap():
    sentences = [f"This is sentence number {i} about the plan." for i in range(300)]
    chunks = split_sentences(" ".join(sentences), size=1000, overlap=200)
    assert max(map(len, chunks)) <= 1000
    assert all(any(s in chunk for chunk in chunks) for s in sentences)
    # Each chunk starts with the end of the previous one, and the repeat is bounded
    for left, right in zip(chunks, chunks[1:]):
        shared = max(n for n in range(len(right) + 1) if left.endswith(right[:n]))
        assert 0 < shared <= 200


def test_overlap_never_pushes_a_chunk_over_the_limit():
    text = " ".join(["A" * 149 + "."] + ["B" * 899 + "."] * 3)
    assert max(map(len, split_sentences(text, 1000, 200))) <= 1000


def test_short_sections_are_kept():
    chunks = chunk_markdown("# A\n\nCosts $5.\n\n# B\n\nCosts $9.", source="x.pdf")
    assert "Costs $5." in chunks[0].page_content and "Costs $9." in chunks[0].page_content


def test_upload_ask_and_clear(client):
    with open(PLAN, "rb") as f:
        body = client.post("/ingest/pdf", files={"file": ("plan.pdf", f)}).json()
    assert body["chunks_added"] == body["total_chunks"] > 0
    answer = client.post("/query", json={"question": "Family deductible?"}).json()
    assert answer["answer"] == "$1,500 per family."
    assert answer["sources"][0]["source"] == "plan.pdf"
    assert answer["evidence"]
    assert any(answer["evidence"] in source["content"] for source in answer["sources"])
    assert client.get("/status").json()["documents"] == ["plan.pdf"]
    assert "Family deductible?" in main.assistant.llm.prompt
    client.post("/clear")
    assert client.get("/status").json()["chunks_indexed"] == 0


def test_index_survives_a_restart(tmp_path):
    embeddings = DeterministicFakeEmbedding(size=32)
    VectorStore(str(tmp_path), embeddings).add(chunk_markdown("# A\n\nText.", "a.pdf"))
    assert VectorStore(str(tmp_path), embeddings).count() == 1


def test_bad_requests(client):
    assert client.post("/ingest/pdf", files={"file": ("a.txt", b"x")}).status_code == 400
    assert client.post("/ingest/pdf", files={"file": ("a.pdf", b"x")}).status_code == 400
    assert client.post("/query", json={"question": "Hi?"}).status_code == 400
    assert client.get("/").status_code == 200
    assert client.get("/sample.pdf").status_code == 200


def test_no_documents_means_no_answer(tmp_path):
    store = VectorStore(str(tmp_path), DeterministicFakeEmbedding(size=32))
    assert Assistant(store, FakeLLM()).ask("Anything?")["answer"] == NO_ANSWER


def test_no_evidence_without_an_answer(client):
    documents = chunk_markdown("# A\n\nCosts $5.", "a.pdf")
    assert main.assistant.find_evidence(NO_ANSWER, documents) == ""
    assert main.assistant.find_evidence("It costs $5.", documents) == "Costs $5."


def test_example_questions_are_valid():
    with open("examples/questions.jsonl") as f:
        assert all({"question", "answer"} <= json.loads(line).keys() for line in f)


def test_model_name_chooses_the_provider(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    assert isinstance(build_llm("gemini-3.5-flash-lite"), ChatGoogleGenerativeAI)
    assert isinstance(build_llm("gpt-4o-mini"), ChatOpenAI)
    assert isinstance(build_llm("google/gemini-3.5-flash-lite"), ChatOpenAI)


def test_answers_can_come_in_blocks(client):
    blocks = [{"type": "text", "text": "It costs "}, {"type": "text", "text": "$25."}]
    main.assistant._llm = type("Blocks", (), {"invoke": lambda self, _: AIMessage(blocks)})()
    with open(PLAN, "rb") as f:
        client.post("/ingest/pdf", files={"file": ("plan.pdf", f)})
    assert client.post("/query", json={"question": "Visit?"}).json()["answer"] == "It costs $25."


def test_evaluation_compares_models(monkeypatch, capsys):
    monkeypatch.setattr(evaluate, "build_llm", lambda model: FakeLLM())
    monkeypatch.setattr(
        evaluate, "VectorStore", lambda path: VectorStore(path, DeterministicFakeEmbedding(size=32))
    )
    evaluate.main(PLAN, "examples/questions.jsonl", "model-a", "model-b")
    output = capsys.readouterr().out
    assert "model-a: accuracy" in output and "model-b: accuracy" in output
