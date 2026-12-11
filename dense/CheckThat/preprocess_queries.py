import json
import csv
from pathlib import Path
from preprocess import normalize_text

def load_tweets(file_path):
    with open(file_path, 'r', encoding="utf-8") as file:
        data = json.load(file)
    return data

def extract_queries(tweets):
    queries = []
    for tweet in tweets:
        query_id = str(tweet["index"])
        query_text = tweet.get("text") or ""
        query_text = normalize_text(query_text)
        if not query_text:
            continue
        query = {
            "query_id": query_id,
            "query": query_text
        }
        queries.append(query)
    return queries

def build_qrels(tweets):
    qrels = {}
    for tweet in tweets:
        query_id = str(tweet["index"])
        publication_id = str(tweet["pubkey"])
        relevance_grade = 1
        qrels.setdefault(query_id, {})
        qrels[query_id][publication_id] = relevance_grade
    return qrels

def save_queries(queries, output_path):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(queries, file, indent=2, ensure_ascii=False)

def save_qrels(qrels, output_path):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, delimiter="\t")
        for query_id, documents in qrels.items():
            for publication_id, grade in documents.items():
                writer.writerow([query_id, "0", publication_id, grade])

if __name__ == "__main__":
    query_path = "../../dataset/CheckThat/en_dev.json"

    tweets = load_tweets(query_path)
    queries = extract_queries(tweets)
    qrels = build_qrels(tweets)

    save_queries(queries, "data/en_dev_queries.json")
    save_qrels(qrels, "data/en_dev_qrels.tsv")

    print("Queries saved:", len(queries))
    print("Relevance judgments saved:", sum(
        len(documents) for documents in qrels.values()
    ))