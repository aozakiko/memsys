"""BM25 with an explicit Chinese unigram/bigram + Latin word analyzer.

No learned word segmenter is required. IDF and average length are computed only
over the permitted partition so unrelated users cannot change a query's score.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import math

from .vector import tokenize


class BM25Index:
    name = 'bm25_chinese_unigram_bigram_latin_word'

    def __init__(self, documents, k1=1.2, b=0.75):
        if not math.isfinite(k1) or k1 <= 0:
            raise ValueError('k1 must be positive and finite')
        if not math.isfinite(b) or not 0 <= b <= 1:
            raise ValueError('b must be in [0,1]')
        self.k1, self.b = float(k1), float(b)
        self.lengths = {}
        self.postings = defaultdict(dict)
        for key, text in documents.items():
            terms = Counter(tokenize(text))
            self.lengths[key] = sum(terms.values())
            for term, count in terms.items():
                self.postings[term][key] = count
        self.total_length = sum(self.lengths.values())

    def search(self, text, allowed=None, count=40):
        if count < 0:
            raise ValueError('count must be non-negative')
        if count == 0:
            return []
        if allowed is None:
            n, total = len(self.lengths), self.total_length
        else:
            allowed = self.lengths.keys() & allowed
            n, total = len(allowed), sum(self.lengths[key] for key in allowed)
        if not n:
            return []
        average = total / n
        if not average:
            return []
        scores = defaultdict(float)
        for term in set(tokenize(text)):
            posting = self.postings.get(term, {})
            matching = posting if allowed is None else allowed.intersection(posting)
            df = len(matching)
            if not df:
                continue
            idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
            for key in matching:
                tf = posting[key]
                normalizer = tf + self.k1 * (1.0 - self.b + self.b * self.lengths[key] / average)
                scores[key] += idf * (tf * (self.k1 + 1.0)) / normalizer
        return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:count]

    def diagnostics(self):
        return dict(backend=self.name, k1=self.k1, b=self.b,
                    documents=len(self.lengths), vocabulary=len(self.postings),
                    idf_scope='allowed_partition_only', query_term_frequency='binary')
