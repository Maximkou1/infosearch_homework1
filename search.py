import numpy as np
from preprocessing import preprocess
from indexing import BM25_K1, BM25_B


def rank(scores: np.ndarray, documents: list[str], top_n: int) -> list[dict]:
    """
    Возвращает топ-n документов по убыванию score
    """
    top_indices = np.argsort(scores)[::-1][:top_n]
    return [{'doc': documents[i], 'score': float(scores[i])} for i in top_indices if scores[i] > 0]


def search_library(query: str, method: str, documents: list[str], index_data: dict, top_n: int = 5) -> list[dict]:
    """
    Поиск через библиотеки (sklearn / rank_bm25)
    """
    query_tokens = preprocess(query)

    if method == 'frequency':
        query_vec = index_data['vectorizer'].transform([" ".join(query_tokens)])
        scores = (index_data['matrix'] @ query_vec.T).toarray().flatten()
    elif method == 'bm25':
        scores = index_data['bm25_model'].get_scores(query_tokens)
    else:
        raise ValueError(f"Неизвестный метод: {method!r}")

    return rank(np.array(scores), documents, top_n)


def search_dict(query: str, method: str, documents: list[str], index_data: dict, top_n: int = 5) -> list[dict]:
    """
    Поиск через словари
    """
    query_tokens = preprocess(query)

    # достаём обратный индекс и количество документов
    inv_index = index_data['inverted_index']
    n_docs = index_data['n_docs']

    # создаём пустой массив по количеству документов
    scores = np.zeros(n_docs)

    if method == 'frequency':
        for token in query_tokens:
            if token in inv_index:
                for doc_id, count in inv_index[token].items():
                    scores[doc_id] += count

    elif method == 'bm25':
        avg_dl = index_data['avg_dl']
        doc_lengths = index_data['doc_lengths']

        for token in query_tokens:
            if token in inv_index:
                idf = index_data['idf'][token]
                for doc_id, tf in inv_index[token].items():
                    numerator = tf * (BM25_K1 + 1)
                    denominator = tf + BM25_K1 * (1 - BM25_B + BM25_B * (doc_lengths[doc_id] / avg_dl))
                    scores[doc_id] += idf * (numerator / denominator)
    else:
        raise ValueError(f"Неизвестный метод: {method!r}")

    return rank(scores, documents, top_n)


def search_matrix(query: str, method: str, documents: list[str], index_data: dict, top_n: int = 5) -> list[dict]:
    """
    Поиск через матрицы
    """
    query_tokens = preprocess(query)

    # словарь соответствия слов и индексов после индексации БД
    word_to_idx = index_data['word_to_idx']
    # создаём пустой вектор запроса по длине слов
    query_vec = np.zeros(len(word_to_idx))

    for token in query_tokens:
        if token in word_to_idx:
            query_vec[word_to_idx[token]] = 1.0

    matrix_key = 'tf_matrix' if method == 'frequency' else 'bm25_matrix'
    if matrix_key not in index_data:
        raise ValueError(f"Неизвестный метод: {method!r}")

    scores = index_data[matrix_key] @ query_vec

    return rank(scores, documents, top_n)
