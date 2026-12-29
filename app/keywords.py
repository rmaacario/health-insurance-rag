"""BM25 keyword search. It finds exact terms, such as an option name, that embeddings blur."""
import re
from collections import Counter
from math import log
from typing import List

K1, B = 1.5, 0.75
WORD = re.compile(r"[a-z0-9]+")

ABBREVIATIONS = {
    "er": "emergency room",
    "pcp": "primary care provider",
    "rx": "prescription drugs",
    "oop": "out-of-pocket",
    "copay": "copayment",
}


def spell_out(query: str) -> str:
    """Replace each abbreviation with its full form, because plans seldom use the short one."""
    return re.sub(r"[A-Za-z]+", lambda m: ABBREVIATIONS.get(m[0].lower(), m[0]), query)


def words(text: str) -> List[str]:
    """Lowercase words, with a simple plural cut so "visits" matches "visit"."""
    found = WORD.findall(text.lower())
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in found]


class KeywordIndex:
    def __init__(self, texts: List[str]):
        self.counts = [Counter(words(text)) for text in texts]
        self.lengths = [sum(count.values()) for count in self.counts]
        self.mean_length = sum(self.lengths) / max(len(texts), 1)
        self.frequency = Counter(word for count in self.counts for word in count)

    def rank(self, query: str) -> List[int]:
        """Positions of the texts that share a word with the query, best first."""
        scores = {}
        total = len(self.counts)
        for word in set(words(query)):
            if word not in self.frequency:
                continue
            weight = log(1 + (total - self.frequency[word] + 0.5) / (self.frequency[word] + 0.5))
            for i, count in enumerate(self.counts):
                if count[word]:
                    norm = K1 * (1 - B + B * self.lengths[i] / self.mean_length)
                    scores[i] = scores.get(i, 0) + weight * count[word] * (K1 + 1) / (count[word] + norm)
        return sorted(scores, key=scores.get, reverse=True)
