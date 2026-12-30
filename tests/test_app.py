import json
from pathlib import Path

import numpy as np
import pymupdf
import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.messages import AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

import app.main as main
from app import config, evaluate, limits
from app.assistant import (
    CONFLICT, NO_ANSWER, NO_MODEL, NOT_IN_CONTEXT, PARTLY_CONFIRMED, UNCONFIRMED, WHICH_SERVICE, Assistant,
)
from app.chunker import chunk_plan, split_sentences
from app.keywords import KeywordIndex, spell_out
from app.llm import build_llm
from app.pdf import Plan, Section, read_pdf
from app.reranker import Reranker
from app.store import VectorStore
from app.suggestions import Suggester
from app.verifier import Claim, Verifier, conflicting, numbers, split_claims
from app.visitors import Visitors

SILVER = "examples/silver.pdf"
ANSWER = "On the Silver plan, a specialist visit costs $60."


class FakeLLM:
    def __init__(self, answer=ANSWER):
        self.answer = answer

    def invoke(self, prompt):
        self.prompt = prompt
        return AIMessage(self.answer)


class FakeRanker:
    """Keeps the order of the search."""

    def predict(self, pairs):
        return np.zeros(len(pairs))


class FakeNLI:
    """Says yes when most of the claim's words are in the premise."""

    def predict(self, pairs, apply_softmax):
        rows = []
        for premise, claim in pairs:
            words = set(claim.lower().replace(",", "").strip(".").split())
            share = len(words & set(premise.lower().replace(",", "").replace(".", "").split())) / len(words)
            rows.append([0, share, 1 - share])
        return np.array(rows)


def make_client(tmp_path, monkeypatch, llm):
    store = VectorStore(str(tmp_path / "index"), DeterministicFakeEmbedding(size=32), Reranker(FakeRanker()))
    monkeypatch.setattr(config, "RETRIEVAL_K", 20)
    monkeypatch.setattr(config, "LOG_PATH", str(tmp_path / "answers.jsonl"))
    limits.recent.clear()
    monkeypatch.setattr(main, "store", store)
    monkeypatch.setattr(main, "assistant", Assistant(store, llm, Verifier(FakeNLI())))
    return TestClient(main.app)


@pytest.fixture
def client(tmp_path, monkeypatch):
    return make_client(tmp_path, monkeypatch, FakeLLM())


def upload(client, path=SILVER, name="silver.pdf"):
    with open(path, "rb") as f:
        return client.post("/ingest/pdf", files={"file": (name, f)})


def test_sections_keep_their_heading_and_page():
    plan = read_pdf(SILVER)
    pages = {section.heading: section.page for section in plan.sections}
    assert plan.title == "Riverside Silver Plan (fictional)"
    assert pages["Deductible"] == 1 and pages["Claims and Appeals"] == 3


def test_every_passage_names_its_plan_and_section():
    document = chunk_plan(Plan("Gold", [Section("Vision", 2, ["One exam a year."])]), "gold.pdf")[0]
    assert document.page_content == "Gold, Vision\nOne exam a year."
    assert document.metadata["page"] == 2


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


def test_numbers_ignore_format():
    assert numbers("$3,000 or 50% in 30 days") == {"3000", "50", "30"}


def test_a_lone_yes_stays_with_its_sentence():
    assert split_claims("No. The plan does not cover it. It costs $5.") == [
        "No. The plan does not cover it.", "It costs $5.",
    ]
    assert split_claims("Yes.") == ["Yes."]


def test_answer_links_to_plan_section_and_page(client):
    upload(client)
    result = client.post("/query", json={"question": "Specialist?"}).json()
    claim = result["claims"][0]
    assert result["answer"] == ANSWER and not result["warning"]
    assert claim["quote"] == "A specialist visit costs $60."
    assert (claim["source"], claim["section"], claim["page"]) == (
        "silver.pdf", "Primary Care and Specialists", 1,
    )
    assert "Specialist?" in main.assistant.llm.prompt


def test_wrong_amount_is_not_shown(tmp_path, monkeypatch):
    client = make_client(tmp_path, monkeypatch, FakeLLM(f"{ANSWER} An ambulance costs $999."))
    upload(client)
    result = client.post("/query", json={"question": "Ambulance costs?"}).json()
    assert "$60" in result["answer"] and "$999" not in result["answer"]
    assert result["warning"] == PARTLY_CONFIRMED


def test_original_pdf_can_be_opened_until_it_is_cleared(client):
    upload(client)
    response = client.get("/documents/silver.pdf")
    assert response.headers["content-type"] == "application/pdf"
    assert response.content == Path(SILVER).read_bytes()
    assert client.get("/documents/other.pdf").status_code == 404
    client.post("/clear")
    assert client.get("/documents/silver.pdf").status_code == 404
    assert client.get("/status").json()["chunks_indexed"] == 0


def test_page_image_highlights_the_quote(client):
    upload(client)
    url = "/documents/silver.pdf/pages/1"
    plain = client.get(url)
    marked = client.get(url, params={"quote": "A specialist visit costs $60."})
    assert plain.headers["content-type"] == "image/png" and plain.content != marked.content
    assert client.get("/documents/silver.pdf/pages/9").status_code == 404
    assert client.get("/documents/other.pdf/pages/1").status_code == 404


def test_log_has_the_cost_but_never_the_question(client):
    upload(client)
    client.post("/query", json={"question": "I have diabetes. Specialist?"})
    log = Path(config.LOG_PATH).read_text()
    assert "diabetes" not in log and '"outcome": "confirmed"' in log
    assert client.get("/metrics").json()["outcomes"] == {"confirmed": 1}


def test_too_many_questions_are_refused(client, monkeypatch):
    upload(client)
    monkeypatch.setattr(config, "REQUESTS_PER_MINUTE", 2)
    limits.recent.clear()
    codes = [client.post("/query", json={"question": "Specialist?"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_uploads_and_questions_have_limits(client, monkeypatch):
    assert client.post("/query", json={"question": "x" * 501}).status_code == 422
    monkeypatch.setattr(config, "MAX_PAGES", 2)
    assert upload(client).status_code == 413


def test_index_survives_a_restart(tmp_path):
    embeddings = DeterministicFakeEmbedding(size=32)
    VectorStore(str(tmp_path), embeddings).add([Document(page_content="A", metadata={"source": "a.pdf"})])
    assert VectorStore(str(tmp_path), embeddings).count() == 1


def test_bad_requests(client, monkeypatch):
    assert client.post("/ingest/pdf", files={"file": ("a.txt", b"x")}).status_code == 400
    assert client.post("/ingest/pdf", files={"file": ("a.pdf", b"x")}).status_code == 400
    assert client.post("/query", json={"question": "Hi?"}).status_code == 400
    assert upload(client).status_code == 200
    assert upload(client).status_code == 409
    monkeypatch.setattr(config, "MAX_UPLOAD_MB", 0)
    assert upload(client, name="big.pdf").status_code == 413


def test_pages_and_samples(client):
    assert client.get("/").status_code == 200
    assert client.get("/samples/gold.pdf").status_code == 200
    assert client.get("/samples/questions.jsonl").status_code == 404


def test_no_answer_has_no_claims(tmp_path, monkeypatch):
    client = make_client(tmp_path, monkeypatch, FakeLLM(NOT_IN_CONTEXT))
    upload(client)
    result = client.post("/query", json={"question": "Dental?"}).json()
    assert result["answer"] == NO_ANSWER and result["claims"] == [] and not result["warning"]


@pytest.mark.parametrize("question", ["How much is it?", "Hi, how much is it?"])
def test_missing_detail_becomes_a_question(tmp_path, monkeypatch, question):
    client = make_client(tmp_path, monkeypatch, FakeLLM(ANSWER))
    upload(client)
    result = client.post("/query", json={"question": question}).json()
    assert result["needs_detail"] and result["answer"] == WHICH_SERVICE


@pytest.mark.parametrize("reply, shown", [
    ("CHAT: Hello! Ask me about your plans.", "Hello! Ask me about your plans."),
    ("CHAT: Hello! A visit costs $5.", NO_ANSWER),
])
def test_small_talk_gets_a_reply_without_prices(tmp_path, monkeypatch, reply, shown):
    class Model(FakeLLM):
        def invoke(self, prompt):
            return AIMessage(reply if "small talk" in prompt else NOT_IN_CONTEXT)

    client = make_client(tmp_path, monkeypatch, Model(ANSWER))
    upload(client)
    result = client.post("/query", json={"question": "Hi"}).json()
    assert result["answer"] == shown and not result["claims"] and not result["sources"]


def test_a_chosen_plan_limits_the_search(client):
    upload(client)
    upload(client, "examples/gold.pdf", "gold.pdf")
    result = client.post("/query", json={"question": "Specialist?", "source": "gold.pdf"}).json()
    assert {s["source"] for s in result["sources"]} == {"gold.pdf"}


def test_suggestions_without_a_confirmed_answer_are_dropped(tmp_path):
    class Writer(FakeLLM):
        def invoke(self, prompt):
            if prompt.startswith("These passages"):
                return AIMessage("1. How much is a specialist?\n2. How much is a dentist?")
            return AIMessage(ANSWER if "specialist?" in prompt else "A dentist costs $999.")

    store = VectorStore(str(tmp_path), DeterministicFakeEmbedding(size=32), Reranker(FakeRanker()))
    store.add(chunk_plan(read_pdf(SILVER), "silver.pdf"))
    assistant = Assistant(store, Writer(), Verifier(FakeNLI()))
    config_k, config.RETRIEVAL_K = config.RETRIEVAL_K, 20
    try:
        assert Suggester(assistant).for_plan("silver.pdf") == ["How much is a specialist?"]
    finally:
        config.RETRIEVAL_K = config_k


def test_table_cells_keep_their_row_and_column(tmp_path):
    page = (pdf := pymupdf.open()).new_page()
    page.insert_text((50, 40), "Lake Plan", fontsize=20)
    rows = [("Visits", "Standard", "Basic"), ("Specialist", "$40", "$50"), ("Hospital", "$450", "$500")]
    for i, row in enumerate(rows):
        for j, cell in enumerate(row):
            box = pymupdf.Rect(50 + 150 * j, 80 + 30 * i, 200 + 150 * j, 110 + 30 * i)
            page.draw_rect(box)
            page.insert_text((box.x0 + 5, box.y0 + 18), cell, fontname="hebo" if i == 0 else "helv")
    pdf.save(tmp_path / "lake.pdf")
    texts = [d.page_content for d in chunk_plan(read_pdf(str(tmp_path / "lake.pdf")), "lake.pdf")]
    assert any(text.endswith("Visits, Basic\nSpecialist\n$50") for text in texts)


def test_keyword_search_finds_the_exact_option():
    index = KeywordIndex(["Specialist, Standard Option", "Specialist, Basic Option", "Ambulance"])
    assert index.rank("specialist visits on basic")[0] == 1


def test_no_documents_means_no_answer(tmp_path):
    store = VectorStore(str(tmp_path), DeterministicFakeEmbedding(size=32), Reranker(FakeRanker()))
    assert Assistant(store, FakeLLM()).ask("Anything?")["answer"] == NO_ANSWER


def test_model_name_chooses_the_provider(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    assert isinstance(build_llm("gemini-3.5-flash-lite"), ChatGoogleGenerativeAI)
    assert isinstance(build_llm("gpt-4o-mini"), ChatOpenAI)
    assert isinstance(build_llm("google/gemini-3.5-flash-lite"), ChatOpenAI)


def test_scoring_rejects_an_amount_from_another_plan():
    record = {"plan": "bronze", "evidence": "A specialist visit costs $90", "must_include": [["$90"]]}
    assert evaluate.is_correct("A visit costs $90.", record)
    assert not evaluate.is_correct("It costs $90 on Bronze and $60 on Silver.", record)
    assert not evaluate.is_correct("A visit costs $900.", record)
    assert not evaluate.is_correct("A visit costs $45.", record)


def test_questions_match_the_plans():
    for record in evaluate.load("questions.jsonl"):
        if "evidence" in record:
            texts = [s.text for s in read_pdf(f"examples/{record['plan']}.pdf").sections]
            assert any(record["evidence"] in text for text in texts), record["question"]
            assert evaluate.is_correct(record["answer"], record), record["question"]


SAVED = {
    "answer": "It costs $60.", "claims": [{}], "warning": "", "needs_detail": False,
    "removed": [], "sources": [], "usage": {}, "seconds": 0,
}


def test_saved_suggestions_need_no_more_calls(client):
    upload(client)
    (main.store.path / "suggestions.json").write_text(json.dumps({"silver.pdf": {"Cost A?": SAVED, "Cost B?": SAVED}}))
    main.suggester.assistant = main.assistant
    main.assistant._llm = None
    assert client.post("/suggestions", json={"source": "silver.pdf"}).json()["questions"] == ["Cost A?", "Cost B?"]
    related = client.post("/suggestions", json={"after": "Cost A?", "source": "silver.pdf"})
    assert related.json()["questions"] == ["Cost B?"]
    for body in ({"question": "Cost A?", "source": "silver.pdf"}, {"question": f"{main.store.titles()['silver.pdf']}: Cost A?"}):
        assert client.post("/query", json=body).json()["answer"] == "It costs $60."


def test_related_questions_stay_on_the_plan_of_the_answer(client):
    upload(client)
    upload(client, "examples/gold.pdf", "gold.pdf")
    saved = {"silver.pdf": {"Cost A?": SAVED, "Cost B?": SAVED}, "gold.pdf": {"Cost C?": SAVED}}
    (main.store.path / "suggestions.json").write_text(json.dumps(saved))
    title = main.store.titles()["silver.pdf"]
    related = client.post("/suggestions", json={"after": "Cost on Silver?", "plans": ["silver.pdf"]}).json()["questions"]
    assert sorted(related) == [f"{title}: Cost A?", f"{title}: Cost B?"]


def test_a_price_cannot_move_to_another_service():
    cell = "In-network: $30 copayment for primary care providers (no deductible) $45 copayment for specialists"
    document = Document("Gold, Visits\n" + cell, metadata={"text": cell})
    verifier = Verifier(FakeNLI())
    assert verifier.check_claim("On Gold, the in-network copayment for specialists is $45.", [document]).supported
    assert not verifier.check_claim("On Gold, the in-network copayment for specialists is $30.", [document]).supported
    assert not verifier.check_claim("On Gold, the out-of-network copayment for specialists is $45.", [document]).supported


def test_a_question_without_an_answer_is_rewritten_once(tmp_path):
    class Rewriter(FakeLLM):
        prompts = []

        def invoke(self, prompt):
            self.prompts.append(prompt)
            if prompt.startswith("A member wrote"):
                return AIMessage("How much is a specialist visit?\nspecialist visit")
            return AIMessage(ANSWER if "probably means" in prompt else NOT_IN_CONTEXT)

    store = VectorStore(str(tmp_path), DeterministicFakeEmbedding(size=32), Reranker(FakeRanker()))
    store.add(chunk_plan(read_pdf(SILVER), "silver.pdf"))
    llm = Rewriter()
    result = Assistant(store, llm, Verifier(FakeNLI())).ask("skin doctor")
    assert result["answer"] == ANSWER and result["rewritten"] == "How much is a specialist visit?"
    assert len(llm.prompts) == 3


@pytest.fixture
def demo(client, monkeypatch):
    """A public demo with one shared plan and two visitors."""
    upload(client)
    monkeypatch.setattr(config, "DEMO", True)
    monkeypatch.setattr(main, "visitors", Visitors())
    return TestClient(main.app), TestClient(main.app)


def plans(visitor):
    return visitor.get("/status").json()["documents"]


def test_a_visitor_pdf_is_private(demo):
    ana, bob = demo
    assert upload(ana, "examples/gold.pdf", "mine.pdf").status_code == 200
    assert plans(ana) == ["mine.pdf", "silver.pdf"] and plans(bob) == ["silver.pdf"]
    for path in ("/documents/mine.pdf", "/documents/mine.pdf/pages/1"):
        assert ana.get(path).status_code == 200 and bob.get(path).status_code == 404
    question = {"question": "How much is a specialist visit?", "source": "mine.pdf"}
    assert ana.post("/query", json=question).status_code == 200
    assert bob.post("/query", json=question).status_code == 404
    sources = bob.post("/query", json={"question": question["question"]}).json()["sources"]
    assert {s["source"] for s in sources} == {"silver.pdf"}
    assert "mine.pdf" not in Path(config.LOG_PATH).read_text()


def test_two_visitors_can_use_the_same_file_name(demo):
    ana, bob = demo
    upload(ana, "examples/gold.pdf", "mine.pdf")
    upload(bob, "examples/bronze.pdf", "mine.pdf")
    titles = [visitor.get("/status").json()["titles"]["mine.pdf"] for visitor in demo]
    assert "Gold" in titles[0] and "Bronze" in titles[1]


def test_a_visitor_removes_only_their_own_pdf(demo):
    ana, bob = demo
    upload(ana, "examples/gold.pdf", "mine.pdf")
    folder = next(iter(main.visitors.spaces.values())).store.path
    bob.post("/clear")
    assert plans(ana) == ["mine.pdf", "silver.pdf"]
    ana.post("/clear")
    assert plans(ana) == plans(bob) == ["silver.pdf"] and not folder.exists()


def test_a_visitor_pdf_expires(demo):
    ana, _ = demo
    upload(ana, "examples/gold.pdf", "mine.pdf")
    space = next(iter(main.visitors.spaces.values()))
    space.last_used -= config.VISITOR_MINUTES * 60 + 1
    assert plans(ana) == ["silver.pdf"] and not space.store.path.exists()


def test_visitor_uploads_have_limits(demo, monkeypatch):
    ana, bob = demo
    monkeypatch.setattr(config, "MAX_VISITORS", 1)
    assert upload(ana, "examples/gold.pdf", "mine.pdf").status_code == 200
    assert upload(ana, "examples/bronze.pdf", "second.pdf").status_code == 409
    assert upload(bob, "examples/gold.pdf", "mine.pdf").status_code == 503


def test_an_invented_cookie_opens_nothing(demo):
    ana, bob = demo
    upload(ana, "examples/gold.pdf", "mine.pdf")
    bob.cookies.set("visitor", "../../etc")
    assert plans(bob) == ["silver.pdf"]


def test_the_day_has_a_question_limit(client, monkeypatch):
    upload(client)
    monkeypatch.setattr(config, "QUESTIONS_PER_DAY", 1)
    monkeypatch.setitem(limits.today, "date", None)
    first, second = (client.post("/query", json={"question": "Specialist?"}).json() for _ in range(2))
    assert first["answer"] == ANSWER and second["passages"] and not second["claims"]


def test_the_plan_is_shown_when_the_model_fails(tmp_path, monkeypatch):
    class Broken:
        def invoke(self, prompt):
            raise RuntimeError("429 quota")

    client = make_client(tmp_path, monkeypatch, Broken())
    upload(client)
    upload(client, "examples/gold.pdf", "gold.pdf")
    result = client.post("/query", json={"question": "How much is a specialist visit?"}).json()
    assert result["warning"] == NO_MODEL and not result["claims"]
    assert {p["source"] for p in result["passages"]} == {"silver.pdf", "gold.pdf"}
    assert client.get("/metrics").json()["outcomes"] == {"passages_only": 1}


def test_reranking_puts_the_best_passage_first():
    class Ranker:
        def predict(self, pairs):
            return [1.0 if "specialist" in passage else 0.0 for _, passage in pairs]

    documents = [Document("glasses"), Document("a specialist visit"), Document("dentist")]
    ordered = Reranker(Ranker()).rerank("specialist", documents)
    assert [d.page_content for d in ordered] == ["a specialist visit", "glasses", "dentist"]


def test_abbreviations_are_spelled_out():
    assert spell_out("ER price?") == "emergency room price?"
    assert spell_out("her PCP") == "her primary care provider"


def test_two_prices_for_the_same_service_are_a_conflict():
    def claim(text, section="Visits", source="a.pdf"):
        return Claim(text, Document(f"Silver Plan, {section}", metadata={"source": source}))

    price = claim("On the Silver Plan, a specialist visit costs $60.")
    assert conflicting([price, claim("Alternatively, under the specialist notes, a specialist visit costs $3.", "Specialist notes")])
    assert conflicting([price, claim("A specialist visit costs $3 according to the correction.")])
    assert not conflicting([price, claim("An out-of-network specialist visit costs $90.")])
    assert not conflicting([price, claim("The first specialist visit costs $0.")])
    assert not conflicting([price, claim("On the Silver Plan, a specialist visit costs $90.", source="b.pdf")])


def test_a_conflict_gives_no_price_and_shows_both_pages(tmp_path, monkeypatch):
    client = make_client(tmp_path, monkeypatch, FakeLLM(f"{ANSWER} On the Silver plan, a specialist visit costs $3."))
    upload(client)
    main.store.add([Document(
        "Riverside Silver Plan, Notes\nA specialist visit costs $3.",
        metadata={"source": "silver.pdf", "plan": "Riverside Silver Plan", "section": "Notes", "page": 3,
                  "text": "A specialist visit costs $3."},
    )])
    result = client.post("/query", json={"question": "Specialist on Silver?"}).json()
    assert result["answer"] == CONFLICT and not result["claims"]
    assert [p["page"] for p in result["passages"]] == [1, 3]


def test_a_service_can_be_named_in_the_sentence_before():
    text = "An emergency room visit costs $150. The fee is waived if the member is admitted to the hospital."
    document = Document(f"Gold Plan, Care\n{text}", metadata={"text": text})
    claim = "The emergency room fee is waived if the member is admitted to the hospital."
    assert Verifier(FakeNLI()).check_claim(claim, [document]).supported


def test_an_unconfirmed_answer_still_shows_the_plan(tmp_path, monkeypatch):
    client = make_client(tmp_path, monkeypatch, FakeLLM("A specialist visit costs $999."))
    upload(client)
    result = client.post("/query", json={"question": "Specialist?"}).json()
    assert result["warning"] == UNCONFIRMED and "$999" not in result["answer"]
    assert result["passages"] and not result["claims"]
    assert client.get("/metrics").json()["outcomes"] == {"not_confirmed": 1}
