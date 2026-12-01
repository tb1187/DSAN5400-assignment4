import csv
from pathlib import Path

import pytest

from matcher.name_matcher import ExactMatch, JaccardSimilarity, LevenshteinDistance, TfidfMatcher

from matcher.eval.eval import evaluate

DATA = Path(__file__).parent / "data" / "test_names.tsv"

def load_pairs(relation=None):
    """Read (name1, name2, relation) rows from test_names.tsv."""
    with open(DATA, encoding="utf-8", newline="") as fp:
        rows = list(csv.DictReader(fp, delimiter="\t"))
    return [(r["name1"], r["name2"]) for r in rows
            if relation is None or r["relation"] == relation]

@pytest.fixture(scope="module")
def tfidf():
    """A tf-idf scorer fit on every name in the test file."""
    names = sorted({n for pair in load_pairs() for n in pair})
    return TfidfMatcher(corpus=names)

# Score tests

def test_exact_match():
    scorer = ExactMatch(None, None)
    for a, b in load_pairs("identical"):
        assert scorer.score(a, b) == 1.0
    for a, b in load_pairs("disjoint") + load_pairs("similar"):
        assert scorer.score(a, b) == 0.0


def test_jaccard_similarity():
    scorer = JaccardSimilarity(None, None)
    for a, b in load_pairs("identical"):
        assert scorer.score(a, b) == 1.0
    for a, b in load_pairs("disjoint"):
        assert scorer.score(a, b) == 0.0
    for a, b in load_pairs("similar"):
        assert 0.0 < scorer.score(a, b) < 1.0
    # {J, o} shared out of {J, o, n, e}
    assert scorer.score("Jon", "Joe") == pytest.approx(2 / 4)


def test_levenshtein():
    scorer = LevenshteinDistance(None, None)
    for a, b in load_pairs("identical"):
        assert scorer.score(a, b) == 1.0
    for a, b in load_pairs("disjoint"):
        assert scorer.score(a, b) == 0.0
    for a, b in load_pairs("similar"):
        assert 0.0 < scorer.score(a, b) < 1.0
    # symmetric: order of the names shouldn't matter
    assert scorer.score("Jon", "Joe") == scorer.score("Joe", "Jon")


def test_tfidf_cosine(tfidf):
    for a, b in load_pairs("identical"):
        assert tfidf.score(a, b) == pytest.approx(1.0)
    for a, b in load_pairs("disjoint"):
        assert tfidf.score(a, b) == pytest.approx(0.0)
    for a, b in load_pairs("similar"):
        assert 0.0 < tfidf.score(a, b) < 1.0
    # a near-spelling should beat an unrelated name
    assert tfidf.score("Barack Obama", "Barak Obama") > tfidf.score("Barack Obama", "Jon Smith")