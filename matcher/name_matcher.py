import Levenshtein
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class NameMatchScorer: 
    """Interface for scoring putative name matches"""
    def __init__(self, name1, name2, threshold=0.5): 
        self.name1 = name1 
        self.name2 = name2
        self.threshold = threshold 
        
    def __str__(self):
        return f'{self.__class__.__name__}: {self.name1} vs. {self.name2}'

    def __repr__(self):
        return (f'{self.__class__.__name__}({self.name1!r}, {self.name2!r}, '
                f'threshold={self.threshold})')

    def score(self, name1, name2): 
        pass

class ExactMatch(NameMatchScorer):
    """Scoring mechanism for exact name matches"""
    def score(self, name1, name2):
        if name1 == name2:
            return 1.0
        else:
            return 0.0

class JaccardSimilarity(NameMatchScorer):
    """Scoring mechanism for Jaccard similarity between names"""
    def score(self, name1, name2):
        s, t = set(name1), set(name2)
        union = s | t
        if not union:          # both names empty
            return 0.0
        return len(s & t) / len(union)

class LevenshteinDistance(NameMatchScorer):
    """Scoring mechanism for Levenshtein distance between names"""
    def score(self, name1, name2):
        return Levenshtein.ratio(name1, name2)

class TfidfMatcher(NameMatchScorer):
    """Cosine similarity between tf-idf vectors of character n-grams."""
    def __init__(self, name1=None, name2=None, threshold=0.5,
                 ngram_range=(1, 4), corpus=None):
        super().__init__(name1, name2, threshold)
        if not (isinstance(ngram_range, tuple) and len(ngram_range) == 2
                and all(isinstance(n, int) for n in ngram_range)
                and 1 <= ngram_range[0] <= ngram_range[1] <= 4):
            raise ValueError(
                f"ngram_range must be a tuple (min_n, max_n) with "
                f"1 <= min_n <= max_n <= 4, got {ngram_range!r}")
        self.ngram_range = ngram_range
        self.vectorizer = TfidfVectorizer(analyzer='char', ngram_range=ngram_range)
        self._cache = {}
        self._fitted = False
        if corpus is not None:
            self.fit(corpus)

    def fit(self, names):
        """Learn the n-gram vocabulary and IDF weights from a list of names."""
        self.vectorizer.fit(names)
        self._cache.clear()
        self._fitted = True
        return self

    def _vector(self, name):
        vec = self._cache.get(name)
        if vec is None:
            vec = self.vectorizer.transform([name])
            self._cache[name] = vec
        return vec

    def score(self, name1, name2):
        if not self._fitted:
            raise RuntimeError("call fit(names) before scoring")
        cos = self._vector(name1).multiply(self._vector(name2)).sum()
        return float(min(cos, 1.0))

class JaroWinkler(NameMatchScorer):
    """Jaro-Winkler similarity: edit-based, with a bonus for a shared prefix."""
    def score(self, name1, name2):
        return Levenshtein.jaro_winkler(name1, name2)

