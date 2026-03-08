import pandas as pd
from preprocessing import preprocess
from indexing import build_library_index, build_dict_index, build_matrix_index
from search import search_library, search_dict, search_matrix
from evaluation import compare


print("Загрузка датасета...")
df = pd.read_csv('dataset_ovsch.csv')
raw_documents = df['question'].tolist()
processed_documents = [preprocess(q) for q in raw_documents]
matrix_index = build_matrix_index(processed_documents)

print("Введите 'exit' для выхода, 'eval' для сравнения методов.\n")

while True:
    query = input("Запрос: ").strip()

    if query == 'exit':
        break

    if query == 'eval':
        print("\n=== Сравнение методов ===")
        compare(processed_documents, raw_documents, matrix_index)
        continue

    implementation = input("Реализация (library / dict / matrix): ").strip()

    for method in ('frequency', 'bm25'):
        print(f"\n=== {method} ===")
        if implementation == 'library':
            index_data = build_library_index(processed_documents, method)
            results = search_library(query, method, raw_documents, index_data)
        elif implementation == 'dict':
            index_data = build_dict_index(processed_documents, method)
            results = search_dict(query, method, raw_documents, index_data)
        else:
            results = search_matrix(query, method, raw_documents, matrix_index)

        for r in results:
            print(f"  {r['score']:.3f} | {r['doc']}")
