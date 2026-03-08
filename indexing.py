from collections import defaultdict, Counter
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from rank_bm25 import BM25Okapi

# параметры для ручного подсчёта bm-25
BM25_K1 = 1.5
BM25_B = 0.75


def build_library_index(docs: list[list[str]], method: str) -> dict:
    """
    Строит обратный индекс с помощью библиотек;
    возвращает {matrix: csr_matrix, vectorizer: CountVectorizer} для frequency
    и {bm25_model: BM25Okapi} для bm-25
    """
    if method == 'frequency':
        vectorizer = CountVectorizer(tokenizer=lambda x: x.split(), token_pattern=None)
        matrix = vectorizer.fit_transform([" ".join(doc) for doc in docs])
        return {'matrix': matrix, 'vectorizer': vectorizer}

    if method == 'bm25':
        return {'bm25_model': BM25Okapi(docs)}

    raise ValueError(f"Неизвестный метод: {method!r}. Ожидается frequency или bm25")


def build_dict_index(docs: list[list[str]], method: str) -> dict:
    """
    Строит обратный индекс через словари;
    возвращает {inverted_index: dict, n_docs: int} для frequency
    и {inverted_index: dict, n_docs: int, doc_lengths: int, avg_dl: int} для bm-25
    """
    # {token: {doc_id: frequency}}
    inverted = defaultdict(lambda: defaultdict(int))

    for doc_id, tokens in enumerate(docs):
        for token in tokens:
            inverted[token][doc_id] += 1

    # какой бы метод ни был, сохраняем обратный индекс и количество документов
    result = {'inverted_index': inverted, 'n_docs': len(docs)}

    if method == 'bm25':
        # считаем длину для каждого документа
        doc_lengths = [len(d) for d in docs]
        result['doc_lengths'] = doc_lengths

        # среднюю длину
        result['avg_dl'] = sum(doc_lengths) / len(docs) if docs else 1.0

        # и idf
        idf = {}
        for token, token_docs in inverted.items():
            df = len(token_docs)
            idf[token] = np.log((len(docs) - df + 0.5) / (df + 0.5) + 1)

        result['idf'] = idf

    elif method != 'frequency':
        raise ValueError(f"Неизвестный метод: {method!r}. Ожидается frequency или bm25")

    return result


def build_matrix_index(docs: list[list[str]]) -> dict:
    """
    Строит tf-матрицу и bm25-матрицу через numpy;
    возвращает {tf_matrix: np.ndarray, bm25_matrix: np.ndarray, word_to_idx: dict, n_docs: iny}
    """
    # получаем отсортированный список всех уникальных слов
    vocabulary = sorted({word for doc in docs for word in doc})
    # словарь соответствия слов и индексов для записи в матрицу
    word_to_idx = {word: i for i, word in enumerate(vocabulary)}

    # считаем количество документов и количество уникальных слов
    n_docs = len(docs)
    n_words = len(vocabulary)

    # создаём пустую матрицу
    tf_matrix = np.zeros((n_docs, n_words))
    # создаём массив с длинами документов
    doc_lengths = np.array([len(doc) for doc in docs])

    for doc_id, doc in enumerate(docs):
        for word, count in Counter(doc).items():
            if word in word_to_idx:
                # сохраняем частоту конкретного слова в конкретном документе
                tf_matrix[doc_id, word_to_idx[word]] = count

    # bm25-матрица
    # для каждого слова считаем количество документов, в котором оно встречается
    df = np.count_nonzero(tf_matrix, axis=0)
    # idf: чем в большем числе документов встречается слово, тем ниже вес
    idf = np.log((n_docs - df + 0.5) / (df + 0.5) + 1)
    # считаем среднюю длину документа
    avg_dl = doc_lengths.mean() if n_docs > 0 else 1.0
    # считаем по формуле
    numerator = tf_matrix * (BM25_K1 + 1)   # числитель
    denominator = tf_matrix + BM25_K1 * (1 - BM25_B + BM25_B * (doc_lengths[:, None] / avg_dl))  # знаменатель
    denominator[denominator == 0] = 1e-9    # если вдруг ноль — заменяем на малое число
    bm25_matrix = idf * (numerator / denominator)

    return {'tf_matrix': tf_matrix, 'bm25_matrix': bm25_matrix, 'word_to_idx': word_to_idx, 'n_docs': n_docs}
