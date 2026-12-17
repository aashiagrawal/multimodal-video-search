"""Okapi BM25 keyword search over transcript segments.

    score(q, d) = sum over query terms t of
        IDF(t) * tf(t, d) * (k1 + 1) / (tf(t, d) + k1 * (1 - b + b * |d| / avgdl))

    IDF(t) = ln(1 + (N - n_t + 0.5) / (n_t + 0.5))

tf(t, d): times term t occurs in document d.  |d|: document length in tokens.
avgdl: mean document length.  N: number of documents.  n_t: documents with t.

- IDF makes rare words count more than common ones ("knead" > "make").
- k1 caps term frequency: a word's 2nd and 3rd occurrences add less and less.
- b normalizes for length: the same match counts more in a short segment.

Why keyword search next to embeddings: dense models are good at meaning but
weak at exact names, numbers, and rare words ("Samantha", "1984"); BM25 is
exact. A segment that shares no query term scores 0 and is left out of the
ranking entirely, so purely visual queries don't get arbitrary speech ranks.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from src import config

# Common English function words: they appear everywhere, so matching them says
# nothing about relevance (IDF would already shrink them, but a short
# transcript has too few documents for IDF to do that reliably).
STOPWORDS = frozenset(
    """a about an and are as at be but by can do does for from had has have he her his i if in into is it its
    me my no not of on or our out she so that the their them then there these they this to too up us was we
    were what when where which who will with you your""".split()
)
_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens without stopwords; possessive/contraction suffixes dropped."""
    tokens = []
    for tok in _TOKEN.findall(text.lower()):
        tok = tok.split("'")[0]
        if tok and tok not in STOPWORDS:
            tokens.append(tok)
    return tokens


class BM25:
    def __init__(self, documents: list[str], k1: float = config.BM25_K1, b: float = config.BM25_B):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(d)) for d in documents]
        self.lengths = [sum(c.values()) for c in self.docs]
        self.avgdl = (sum(self.lengths) / len(self.docs)) if self.docs else 0.0
        n = len(self.docs)
        df = Counter(term for doc in self.docs for term in doc)
        self.idf = {t: math.log(1 + (n - n_t + 0.5) / (n_t + 0.5)) for t, n_t in df.items()}

    def scores(self, query: str) -> list[float]:
        """BM25 score of every document for the query (0 = no shared term)."""
        terms = set(tokenize(query))  # a term repeated in the query counts once
        out = []
        for doc, length in zip(self.docs, self.lengths):
            norm = self.k1 * (1 - self.b + self.b * length / self.avgdl) if self.avgdl else self.k1
            s = 0.0
            for t in terms:
                tf = doc.get(t, 0)
                if tf:
                    s += self.idf[t] * tf * (self.k1 + 1) / (tf + norm)
            out.append(s)
        return out

    def matched_terms(self, query: str, doc_index: int) -> list[str]:
        """Query terms that occur in one document (for highlighting)."""
        return sorted(set(tokenize(query)) & set(self.docs[doc_index]))
