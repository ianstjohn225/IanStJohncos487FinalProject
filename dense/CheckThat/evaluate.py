"""Evaluates the performance of a given model's results results across the metrics: precision@10, nDCG, nDCG@5,
precision@5 partial, precision@5 relevant, MRR partial, MRR relevant"""
import pytrec_eval
import argparse
import os
from pathlib import Path

def load_qrels(qrel_path):
    qrels = {}
    with open(qrel_path, 'r', encoding="utf-8") as file:
        for line in file:
            fields = line.split()
            query_id = fields[0]
            document_id = fields[2]
            relevance_grade = int(fields[3])
            qrels.setdefault(query_id, {})
            qrels[query_id][document_id] = relevance_grade
    return qrels

def load_run(run_path):
    run = {}
    with open(run_path, 'r', encoding="utf-8") as file:
        for line in file:
            fields = line.split()
            query_id = fields[0]
            document_id = fields[2]
            score = float(fields[4])
            run.setdefault(query_id, {})
            run[query_id][document_id] = score
    return run

def load_ranked_run(run_path):
    ranked_run = {}

    with open(run_path, 'r', encoding="utf-8") as file:
        for line in file:
            fields = line.split()
            query_id = fields[0]
            document_id = fields[2]
            rank = int(fields[3])
            ranked_run.setdefault(query_id, [])
            entry = {"document_id": document_id, "rank": rank}
            ranked_run[query_id].append(entry)

    return ranked_run

def binarize_qrels(qrels, threshold):
    binary_qrels = {}
    for query_id in qrels:
        binary_qrels[query_id] = {}
        for document_id, grade in qrels[query_id].items():
            if grade >= threshold:
                binary_qrels[query_id][document_id] = 1
            else:
                binary_qrels[query_id][document_id] = 0
    return binary_qrels

def reciprocal_rank(qrels, ranked_run, threshold=1, k=5):
    reciprocal_ranks = {}
    for query_id in qrels:
        reciprocal_ranks[query_id] = 0.0
        documents = ranked_run.get(query_id, [])
        ranked_documents = sorted(documents, key=lambda entry: entry["rank"])
        for entry in ranked_documents:
            document_id = entry["document_id"]
            rank = entry["rank"]
            if rank > k:
                break
            grade = qrels[query_id].get(document_id, 0)
            if grade >= threshold:
                reciprocal_ranks[query_id] = 1.0 / rank
                break
    return reciprocal_ranks

def evaluate_run(qrels, ranked_run, k=5):
    rr = reciprocal_rank(qrels, ranked_run, threshold=1, k=k)
    if not rr:
        raise ValueError("No judged queries available for evaluation")
    mrr = sum(rr.values()) / len(rr)
    hit_at_1 = sum(value == 1.0 for value in rr.values()) / len(rr)
    hit_at_k = sum(value > 0 for value in rr.values()) / len(rr)
    metrics = {
        f"MRR@{k}": mrr,
        "Hit@1": hit_at_1,
        f"Hit@{k}": hit_at_k
    }
    return metrics

def average_metrics(results):
    averages = {}
    if not results:
        return {}
    metric_names = next(iter(results.values())).keys()
    for metric in metric_names:
        total = sum(query_metrics[metric] for query_metrics in results.values())
        averages[metric] = total/len(results)

    return averages

def validate_run(qrels, ranked_run, k=5):
    if k <= 0:
        raise ValueError("Retrieval depth k must be a positive integer")
    judged_queries = set(qrels)
    retrieved_queries = set(ranked_run)
    missing_queries = judged_queries - retrieved_queries
    unexpected_queries = retrieved_queries - judged_queries
    print("Judged queries:", len(judged_queries))
    print("Retrieved queries:", len(retrieved_queries))
    print("Missing queries:", len(missing_queries))
    print("Unexpected queries:", len(unexpected_queries))
    if missing_queries:
        print(
            f"Warning: {len(missing_queries)} missing queries "
            "will receive a reciprocal rank of zero."
        )
    if unexpected_queries:
        raise ValueError("Run contains unexpected query IDs")
    expected_ranks = list(range(1, k + 1))
    for query_id, documents in ranked_run.items():
        if len(documents) != k:
            raise ValueError(
                f"Query {query_id} returned {len(documents)} "
                f"publications; expected {k}"
            )
        document_ids = [entry["document_id"] for entry in documents]
        unique_documents = set(document_ids)
        if len(document_ids) != len(unique_documents):
            raise ValueError(
                f"Query {query_id} contains duplicate publications: "
                f"{len(document_ids)} retrieved, "
                f"{len(unique_documents)} unique."
            )
        ranks = [entry["rank"] for entry in documents]
        if sorted(ranks) != expected_ranks:
            raise ValueError(
                f"Query {query_id} contains invalid retrieval ranks: "
                f"Expected {expected_ranks}, but received {ranks}."
            )
    print("Retrieval structure validation passed.")
        

if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description="Perform search using ColBERT")
        
    parser.add_argument("--qrels", "-d", default="data/en_dev_qrels.tsv", help="Path to qrel of evaluated documents")
    parser.add_argument("--run", default="Retrieval Results/CheckThat_publication_dense_en_dev.tsv", help="Path to .tsv with results from the search queries")
    parser.add_argument("--k", type=int, default=5, help="Number of returned paragraphs/papers")

    args = parser.parse_args()
    qrel_name = Path(args.qrels).stem
    run_name = Path(args.run).stem

    qrel_split = Path(args.qrels).stem.removesuffix("_qrels")

    run_name = Path(args.run).stem
    run_split = run_name.removeprefix(
        "CheckThat_publication_dense_"
    ).split("_ql", 1)[0]
    # if qrel_split != run_split:
    #     raise ValueError(
    #         f"Dataset split mismatch: qrels are {qrel_split}, "
    #         f"but retrieval results are {run_split}."
    #     )

    qrels = load_qrels(args.qrels)
    ranked_run = load_ranked_run(args.run)

    validate_run(qrels, ranked_run, k=args.k)

    metrics = evaluate_run(qrels, ranked_run, k=args.k)

    print("\nCheckThat! Publication Retrieval Metrics:")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")