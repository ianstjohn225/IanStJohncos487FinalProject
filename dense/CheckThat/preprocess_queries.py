import argparse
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

def extract_qrels(tweets):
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
    parser = argparse.ArgumentParser(
        description="Preprocess CheckThat! queries and relevance judgments"
    )

    parser.add_argument(
        "--query_path", "-q",
        default="../../dataset/CheckThat/en_dev.json",
        help="Path to the original CheckThat! tweet dataset"
    )

    parser.add_argument(
        "--queries_output",
        default="data/en_dev_queries.json",
        help="Path to save preprocessed queries"
    )

    parser.add_argument(
        "--qrels_output",
        default="data/en_dev_qrels.tsv",
        help="Path to save relevance judgments"
    )

    args = parser.parse_args()

    # Load original tweets
    tweets = load_tweets(args.query_path)
    print("Tweets loaded:", len(tweets))

    # Extract queries and relevance judgments
    queries = extract_queries(tweets)
    qrels = extract_qrels(tweets)

    # Validate query and qrel alignment
    query_ids = {
        str(record["query_id"])
        for record in queries
    }

    qrel_ids = set(qrels)

    if query_ids != qrel_ids:
        raise ValueError(
            f"Query and qrel IDs do not match: "
            f"{len(query_ids - qrel_ids)} queries without qrels, "
            f"{len(qrel_ids - query_ids)} qrels without queries"
        )

    # Create output directories
    Path(args.queries_output).parent.mkdir(
        parents=True, exist_ok=True
    )

    Path(args.qrels_output).parent.mkdir(
        parents=True, exist_ok=True
    )

    # Save queries and relevance judgments
    save_queries(queries, args.queries_output)
    save_qrels(qrels, args.qrels_output)

    # Print summary statistics
    print("\nQuery preprocessing statistics:")
    print("Tweets loaded:", len(tweets))
    print("Queries extracted:", len(queries))
    print("Unique query IDs:", len(query_ids))
    print("Queries with relevance judgments:", len(qrels))

    print("Total relevance judgments:", sum(
        len(documents) for documents in qrels.values()
    ))

    print("Queries saved to:", args.queries_output)
    print("Qrels saved to:", args.qrels_output)