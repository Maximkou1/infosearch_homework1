from collections import defaultdict
import numpy as np
from search import search_matrix


def make_query(tokens: list[str], top_n: int = 3) -> str:
    """
    Строит запрос из top_n самых частотных токенов документа
    """
    if not tokens:
        return ""

    counts = defaultdict(int)
    for t in tokens:
        counts[t] = counts.get(t, 0) + 1

    return " ".join(sorted(counts, key=counts.get, reverse=True)[:top_n])


def evaluate(processed_documents: list[list[str]], raw_documents: list[str], index_data: dict, method: str, k: int = 5,
             sample_size: int = 200) -> dict:
    """
    Оценивает качество поиска:
    запрос строится из частотных слов документа, проверяется попадание изначального документа в топ-k
    """
    # делаем выборку документов
    indices = np.linspace(0, len(processed_documents) - 1, sample_size, dtype=int)

    reciprocal_ranks = []
    hits = 0

    for doc_id in indices:
        query = make_query(processed_documents[doc_id])
        if not query:
            continue

        results = search_matrix(query, method, raw_documents, index_data, top_n=k)
        result_docs = [r['doc'] for r in results]

        original_doc = raw_documents[doc_id]

        if original_doc in result_docs:
            # считаем попадания
            hits += 1
            # и ранг
            rank = result_docs.index(original_doc) + 1
            reciprocal_ranks.append(1.0 / rank)
        else:
            reciprocal_ranks.append(0.0)

    recall = hits / len(indices)
    mrr = float(np.mean(reciprocal_ranks))

    return {'method': method, f'recall@{k}': recall, 'mrr': mrr}


def compare(processed_documents: list[list[str]], raw_documents: list[str], index_data: dict, k: int = 5,
            sample_size: int = 200) -> None:
    """
    Выводит сравнение frequency и bm25 по recall@k и MRR
    """
    for method in ('frequency', 'bm25'):
        metrics = evaluate(processed_documents, raw_documents, index_data, method, k, sample_size)

        print(f"{method:>10} | "f"Recall@{k}: {metrics[f'recall@{k}']:.3f} | "f"MRR: {metrics['mrr']:.3f}")
