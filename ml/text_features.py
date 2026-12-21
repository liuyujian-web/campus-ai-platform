"""Train-fitted character n-grams with fixed label mapping; NumPy only."""
from collections import Counter
from types import MappingProxyType

import numpy as np


LABELS = ('abuse', 'ad', 'normal', 'privacy')


def _documents(documents):
    if isinstance(documents, (str, bytes)):
        raise ValueError('Pass an iterable of text strings, not a single string.')
    values = list(documents)
    if any(not isinstance(value, str) for value in values):
        raise ValueError('Every document must be a string.')
    return values


class CharVectorizer:
    """Verbatim Unicode character n-grams, deterministic document-frequency filtering.

    No lowercasing, whitespace stripping, tokenization or Unicode normalization.
    IDF = log((1 + n_train) / (1 + document_frequency)) + 1.
    TF-IDF uses raw counts followed by row L2 normalization; zero rows stay zero.
    """
    def __init__(self, ngram_range=(1, 2), weighting='count', min_df=1):
        if (not isinstance(ngram_range, tuple) or len(ngram_range) != 2
                or any(type(value) is not int for value in ngram_range)
                or not 1 <= ngram_range[0] <= ngram_range[1] <= 2):
            raise ValueError('ngram_range must be (1, 1), (1, 2), or (2, 2).')
        if weighting not in ('count', 'binary', 'tfidf'):
            raise ValueError('weighting must be count, binary, or tfidf.')
        if type(min_df) is not int or min_df < 1:
            raise ValueError('min_df must be a positive integer document count.')
        self.ngram_range, self.weighting, self.min_df = ngram_range, weighting, min_df

    def _ngrams(self, text):
        low, high = self.ngram_range
        return (text[index:index + size] for size in range(low, high + 1)
                for index in range(len(text) - size + 1))

    def _require_fit(self):
        if not hasattr(self, 'vocabulary_'):
            raise ValueError('Fit the vectorizer on training documents first.')

    def fit(self, documents):
        documents = _documents(documents)
        if not documents:
            raise ValueError('Training documents must be nonempty.')
        frequencies = Counter()
        for document in documents:
            frequencies.update(set(self._ngrams(document)))
        names = tuple(sorted(term for term, df in frequencies.items() if df >= self.min_df))
        if not names:
            raise ValueError('No features remain after n-gram extraction and min_df filtering.')
        # Build all state before replacing a previously fitted vocabulary.
        df = np.array([frequencies[name] for name in names], dtype=np.int64)
        idf = np.log((1 + len(documents)) / (1 + df)) + 1
        df.flags.writeable = False
        idf.flags.writeable = False
        self.feature_names_ = names
        self.vocabulary_ = MappingProxyType({name: index for index, name in enumerate(names)})
        self.document_frequency_, self.idf_ = df, idf
        self.n_documents_ = len(documents)
        return self

    def transform(self, documents):
        self._require_fit()
        documents = _documents(documents)
        matrix = np.zeros((len(documents), len(self.feature_names_)), dtype=np.float32)
        for row, document in enumerate(documents):
            for term, count in Counter(self._ngrams(document)).items():
                column = self.vocabulary_.get(term)
                if column is not None:
                    matrix[row, column] = 1 if self.weighting == 'binary' else count
        if self.weighting == 'tfidf':
            matrix *= self.idf_.astype(np.float32)
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            np.divide(matrix, norms, out=matrix, where=norms != 0)
        return matrix

    def fit_transform(self, documents):
        documents = _documents(documents)
        return self.fit(documents).transform(documents)

    def coverage(self, documents):
        """Count n-gram occurrences, not unique n-grams; filtering also causes OOV."""
        self._require_fit()
        total = unknown = zero_rows = 0
        documents = _documents(documents)
        for document in documents:
            counts = Counter(self._ngrams(document))
            known = sum(count for term, count in counts.items() if term in self.vocabulary_)
            count = sum(counts.values())
            total += count
            unknown += count - known
            zero_rows += known == 0
        return {'rows': len(documents), 'ngram_occurrences': total,
                'unknown_occurrences': unknown,
                'unknown_rate': unknown / total if total else None, 'zero_feature_rows': zero_rows}


def prepare_text_features(train_rows, test_rows, *, ngram_range=(1, 2), weighting='count', min_df=1):
    """Only text affects X; labels use the fixed task vocabulary, never label_source."""
    train_rows, test_rows = list(train_rows), list(test_rows)

    def columns(rows):
        try:
            documents = [row['text'] for row in rows]
            labels = [row['label'] for row in rows]
        except (KeyError, TypeError) as error:
            raise ValueError('Each row needs text and label.') from error
        if any(not isinstance(label, str) or label not in LABELS for label in labels):
            raise ValueError('Unknown label; expected abuse/ad/normal/privacy.')
        return documents, np.array([LABELS.index(label) for label in labels], dtype=np.int64)

    train_text, y_train = columns(train_rows)
    test_text, y_test = columns(test_rows)
    vectorizer = CharVectorizer(ngram_range=ngram_range, weighting=weighting, min_df=min_df)
    x_train = vectorizer.fit_transform(train_text)
    x_test = vectorizer.transform(test_text)
    return x_train, x_test, y_train, y_test, vectorizer
