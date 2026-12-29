"""Check every sentence of an answer against the retrieved passages."""
import re
from dataclasses import dataclass
from itertools import combinations
from typing import List, Optional

import nltk
import numpy as np
from langchain_core.documents import Document

from app import config
from app.chunker import sentences

NEIGHBOURS = 2  # sentences before and after
# Where a new price starts in a table cell that has no full stops, such as "$30 for X $45 for Y"
NEXT_PRICE = re.compile(
    r"(?<!\bplus)(?<!\band)(?<!\bor)(?<!\bof)(?<!\bis)(?<!\bare)(?<!\bto)(?<!\bthan)(?<!\bthe)(?<!\ba)(?<!\bfirst)"
    r"(?<![:,\-(]) (?=\$[\d,.]+ (?:copay|per |for |each ))"
    r"|(?<=;) and (?=\$)| or (?=for an? )"
)
# Words that change the price. The small model confuses them, so the source must have the same ones
KEY_TERMS = [re.compile(term, re.IGNORECASE) for term in (
    r"\bprimary care\b|\bPCP\b", r"\bspecialists?\b", r"\bin-network\b", r"\bout-of-network\b",
    r"\bgeneric\b", r"\bbrand", r"\binpatient\b", r"\boutpatient\b", r"\burgent care\b", r"\bemergency room\b",
    r"\bnon-?preferred\b", r"\bground\b", r"\bair\b", r"\bdeductible\b", r"\bout-of-pocket\b",
)]
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
AMOUNT = re.compile(r"\$[\d,]*\d(?:\.\d+)?|\d+(?:\.\d+)?%")
WORD = re.compile(r"[a-z]+(?:-[a-z]+)*")
# Words that do not say which service or situation a price is for
FILLER = set("""a according also alternatively an and another are as at but correction corrected cost costs current for however in is it notes of on or
pay plan the there to under updated with you your""".split())


@dataclass
class Claim:
    text: str
    document: Optional[Document] = None
    quote: str = ""

    @property
    def supported(self) -> bool:
        return self.document is not None


def amounts(text: str) -> set:
    return set(AMOUNT.findall(text))


def numbers(text: str) -> set:
    return {n.replace(",", "") for n in NUMBER.findall(text)}


def has_key_terms(source: str, claim: str) -> bool:
    return all(term.search(source) for term in KEY_TERMS if term.search(claim))


def same_service(first: Claim, second: Claim) -> bool:
    """Both sentences are about one plan and have the same words, the amounts and the section name aside."""
    if first.document.metadata["source"] != second.document.metadata["source"]:
        return False
    if any(bool(term.search(first.text)) != bool(term.search(second.text)) for term in KEY_TERMS):
        return False
    words = [set(WORD.findall(claim.text.lower())) - FILLER for claim in (first, second)]
    labels = [set(WORD.findall(c.document.page_content.split("\n")[0].lower())) for c in (first, second)]
    return not words[0] - words[1] - labels[0] and not words[1] - words[0] - labels[1]


def conflicting(claims: List[Claim]) -> List[Claim]:
    """The sentences that give different prices for the same thing."""
    priced = [claim for claim in claims if claim.supported and amounts(claim.text)]
    pairs = [
        pair for pair in combinations(priced, 2)
        if not amounts(pair[0].text) & amounts(pair[1].text) and same_service(*pair)
    ]
    return [claim for claim in priced if any(claim is one for pair in pairs for one in pair)]


def split_prices(sentence: str) -> List[str]:
    """One text for each price. The start of the cell, such as "In-network:", is kept in all of them."""
    first, *others = NEXT_PRICE.split(sentence)
    if "$" not in first:
        return [sentence]
    label = re.match(r"[^:$]{1,40}: ", first)
    start = label.group() if label else ""
    return [first, *(f"{start}{other}" for other in others)]


def split_claims(answer: str) -> List[str]:
    """Sentences, with a lone "Yes." or "No." joined to the one that follows."""
    claims, start = [], ""
    for sentence in nltk.sent_tokenize(answer):
        text = f"{start} {sentence}".strip()
        start = text if len(text.split()) < 3 else ""
        if not start:
            claims.append(text)
    return claims + [start] if start else claims


class Verifier:
    """A claim needs a source sentence that has all its numbers and entails it.

    That sentence with its neighbours must entail it too. That catches a real number used for the
    wrong thing. The whole passage is too much text for this small model, which then rejects true claims.
    """

    def __init__(self, model=None):
        self._model = model

    @property
    def model(self):
        if self._model is None:  # loaded on first use
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(config.NLI_MODEL)
        return self._model

    def entails(self, premises: List[str], claim: str) -> np.ndarray:
        """Probability that each premise entails the claim."""
        return self.model.predict([(p, claim) for p in premises], apply_softmax=True)[:, 1]

    def check_claim(self, claim: str, documents: List[Document]) -> Claim:
        candidates = []
        for document in documents:
            label = document.page_content.split("\n")[0]
            text = sentences(document.metadata["text"])
            for i, sentence in enumerate(text):
                parts = [p for p in split_prices(sentence) if numbers(claim) <= numbers(f"{label} {p}")]
                if parts or numbers(claim) <= numbers(f"{label} {sentence}"):
                    nearby = " ".join(text[max(i - NEIGHBOURS, 0): i + NEIGHBOURS + 1])
                    for part in parts or [sentence]:
                        # A sentence without a price, such as "The fee is waived", may name the service just before
                        if not has_key_terms(f"{label} {part if numbers(claim) else nearby}", claim):
                            continue
                        candidates.append((document, sentence, f"{label}\n{part}", f"{label}\n{nearby}"))
        if not candidates:
            return Claim(claim)
        by_sentence = self.entails([c[2] for c in candidates], claim)
        with_neighbours = self.entails([c[3] for c in candidates], claim)
        scores = np.minimum(by_sentence, with_neighbours)
        best = int(np.argmax(scores))
        if scores[best] < config.NLI_THRESHOLD:
            return Claim(claim)
        document, quote = candidates[best][:2]
        return Claim(claim, document, quote)

    def check(self, answer: str, documents: List[Document]) -> List[Claim]:
        return [self.check_claim(claim, documents) for claim in split_claims(answer)]
