"""Finding the right passage in the company's policy documents.

This is the "retrieval" in retrieval-augmented generation (RAG): the AI answers a
policy question from a passage we hand it, not from memory.

Only documents are searched this way. Customers are looked up by exact case number
instead, because a search that returns "similar" customers would hand out the wrong
person's data.

TF-IDF scores a passage by the words it shares with the question, giving rare words
more weight. It is old, free and runs here, so no question leaves the computer.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

FOLDER = Path(__file__).with_name("policy_documents")
PASSAGES: int = 4


@dataclass(frozen=True)
class Passage:
    document: str
    heading: str
    text: str


def read_passages(folder: Path = FOLDER) -> list[Passage]:
    """One passage per ``##`` heading."""
    found = []
    for path in sorted(folder.glob("*.md")):
        title, *parts = path.read_text(encoding="utf-8").split("\n## ")
        for part in parts:
            heading, _, text = part.partition("\n")
            found.append(Passage(title.strip("# \n"), heading.strip(), text.strip()))
    return found


class DocumentSearch:
    def __init__(self, passages: list[Passage] | None = None) -> None:
        self.passages = passages or read_passages()
        # Whole words did better than pieces of words on 24 trial questions, 23 against 20.
        self.vectors = TfidfVectorizer(stop_words="english", sublinear_tf=True)
        self.table = self.vectors.fit_transform(
            f"{p.document} {p.heading} {p.heading} {p.text}" for p in self.passages)

    def find(self, question: str, how_many: int = PASSAGES) -> list[Passage]:
        scores = (self.table @ self.vectors.transform([question]).T).toarray().ravel()
        best = scores.argsort()[::-1][:how_many]
        return [self.passages[i] for i in best if scores[i] > 0]


@lru_cache(maxsize=1)
def policy_search() -> DocumentSearch:
    return DocumentSearch()
