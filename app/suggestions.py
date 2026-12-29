"""Suggest questions the assistant can answer.

They are written and answered once for each plan, then saved with their answers. Related questions
come from the same list. Neither costs an extra call to the model.
"""
import json
import logging
import re
from itertools import zip_longest
from pathlib import Path
from threading import Lock
from typing import Dict, List, Optional, Sequence

import numpy as np

from app.assistant import Assistant

logger = logging.getLogger("uvicorn.error")

QUESTIONS_PER_PLAN = 8
TOPICS = [
    "yearly deductible per person",
    "primary care office visit copayment",
    "specialist office visit copayment",
    "emergency room and urgent care cost",
    "generic and brand-name prescription drugs cost",
    "inpatient hospital admission cost",
    "out-of-pocket maximum per year",
    "services that are not covered",
]
PROMPT = """These passages come from a health plan. The first line of each one names the plan and the section.

Write {count} short questions that a member would ask and that the passages answer completely. Cover different services.
Each question must stand alone: name the service, and the option (such as Standard or Basic) if there is one.
Do not name the plan. Write one question per line, with no numbering.

{context}"""


class Suggester:
    def __init__(self, assistant: Assistant, can_write: bool = True):
        self.assistant = assistant
        self.can_write = can_write  # off in the demo, to keep the budget for real questions
        self.lock = Lock()  # two visitors must not pay for the same list

    def for_plan(self, source: Optional[str], count: int = 4) -> List[str]:
        """The first questions of one plan, or some of each plan when there is no source."""
        if source:
            return list(self._answers(source))[:count]
        sources = self.assistant.store.sources()
        by_turns = zip_longest(*(self._named(name) for name in sources))
        return [q for turn in by_turns for q in turn if q][:count]

    def after(self, question: str, source: Optional[str], plans: Sequence[str] = (), count: int = 2) -> List[str]:
        """The saved questions closest in meaning, from the plans that the answer used."""
        sources = [source] if source else [s for s in self.assistant.store.sources() if not plans or s in plans]
        saved = [q for name in sources for q in (self._answers(name) if source else self._named(name))]
        others = [q for q in saved if q != question]
        if not others:
            return []
        embeddings = self.assistant.store.embeddings
        scores = np.array(embeddings.embed_documents(others)) @ np.array(embeddings.embed_query(question))
        return [others[i] for i in np.argsort(-scores)[:count]]

    def saved_answer(self, question: str, source: Optional[str]) -> Optional[dict]:
        """The answer that was already checked, when the question is one of the suggestions."""
        saved = self._saved()
        if source:
            return saved.get(source, {}).get(question)
        titles = self.assistant.store.titles()
        for name, answers in saved.items():
            text = question.removeprefix(f"{titles.get(name, name)}: ")
            if text != question and text in answers:
                return answers[text]
        return None

    def _named(self, source: str) -> List[str]:
        title = self.assistant.store.titles().get(source, source)
        return [f"{title}: {question}" for question in self._answers(source)]

    @property
    def path(self) -> Path:
        return self.assistant.store.path / "suggestions.json"

    def _saved(self) -> Dict[str, Dict[str, dict]]:
        return json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}

    def _answers(self, source: str) -> Dict[str, dict]:
        with self.lock:
            saved = self._saved()
            if self.can_write and source not in saved and source in self.assistant.store.sources():
                answers = self._write(source)
                if answers:
                    saved[source] = answers
                    self.path.write_text(json.dumps(saved, indent=2), encoding="utf-8")
            return saved.get(source, {})

    def _write(self, source: str) -> Dict[str, dict]:
        documents = [d for topic in TOPICS for d in self.assistant.store.search(topic, 2, source)]
        prompt = PROMPT.format(
            count=QUESTIONS_PER_PLAN, context="\n\n---\n\n".join(d.page_content for d in documents)
        )
        lines = self.assistant.llm.invoke(prompt).text.splitlines()
        questions = [re.sub(r"^[\s\d.*-]+", "", line).strip() for line in lines]
        answers = {q: self._confirmed(q, source) for q in questions if q.endswith("?")}
        return {q: answer for q, answer in answers.items() if answer}

    def _confirmed(self, question: str, source: str) -> Optional[dict]:
        try:
            result = self.assistant.ask(question, source)
        except Exception as error:  # one busy moment of the model should not lose the whole list
            logger.warning("Could not check a suggestion: %s", type(error).__name__)
            return None
        if not result["claims"] or result["warning"]:
            return None
        return result | {"usage": {}, "seconds": 0}  # showing it again is free
