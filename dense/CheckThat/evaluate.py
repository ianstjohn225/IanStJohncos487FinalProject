"""Evaluates the performance of a given model's results results across the metrics: precision@10, nDCG, nDCG@5,
precision@5 partial, precision@5 relevant, MRR partial, MRR relevant"""
import pytrec_eval
import argparse
import os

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
            score = float(fields[4])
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

def reciprocal_rank(qrels, ranked_run, threshold):
    reciprocal_ranks = {}
    for query_id in qrels:
        reciprocal_ranks[query_id] = 0.0
        documents = ranked_run.get(query_id, [])
        ranked_documents = sorted(documents, key=lambda entry: entry["rank"])
        for entry in ranked_documents:
            document_id = entry["document_id"]
            rank = entry["rank"]
            grade = qrels[query_id].get(document_id, 0)
            if grade >= threshold:
                reciprocal_ranks[query_id] = 1.0 / rank
                break
    return reciprocal_ranks

def evaluate_run(qrels, run, ranked_run):
    metrics = {"ndcg", "ndcg_cut_5", "P_10"}
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, metrics)
    results = evaluator.evaluate(run)    
    binary_qrels_1 = binarize_qrels(qrels, 1)
    binary_qrels_2 = binarize_qrels(qrels, 2)
    metrics_2 = {"P_5"}
    evaluator_1 = pytrec_eval.RelevanceEvaluator(binary_qrels_1, metrics_2)
    evaluator_2 = pytrec_eval.RelevanceEvaluator(binary_qrels_2, metrics_2)
    results_1 = evaluator_1.evaluate(run)
    results_2 = evaluator_2.evaluate(run)
    rr_partial = reciprocal_rank(qrels, ranked_run, threshold=1)
    rr_relevant = reciprocal_rank(qrels, ranked_run, threshold=2)
    for query_id in results:
        results[query_id]["P_5_partial"] = results_1[query_id]["P_5"]
        results[query_id]["P_5_relevant"] = results_2[query_id]["P_5"]
        results[query_id]["MRR_partial"] = rr_partial[query_id]
        results[query_id]["MRR_relevant"] = rr_relevant[query_id]
    return results

def average_metrics(results):
    averages = {}
    if not results:
        return {}
    metric_names = next(iter(results.values())).keys()
    for metric in metric_names:
        total = sum(query_metrics[metric] for query_metrics in results.values())
        averages[metric] = total/len(results)

    return averages

if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description="Perform search using ColBERT")
        
    parser.add_argument("--qrels", "-d", default="/mnt/netstore1_datasets/IR26/Study_paper_qrel.tsv", help="Path to qrel of evaluated documents")
    parser.add_argument("--run", default="Retrieval Results/WOMM_paper_dense_study.tsv", help="Path to .tsv with results from the search queries")

    args = parser.parse_args()
    qrels_arg = args.qrels
    run_arg = args.run

    qrel_filename = os.path.basename(args.qrels)
    run_filename = os.path.basename(args.run)

    if "paragraph" in qrel_filename.lower():
        qrel_type = "paragraph"
    elif "paper" in qrel_filename.lower():
        qrel_type = "paper"
    else:
        raise ValueError("Unknown qrel retrieval type")
    
    if "paragraph" in run_filename.lower():
        run_type = "paragraph"
    elif "paper" in run_filename.lower():
        run_type = "paper"
    else:
        raise ValueError("Unknown run retrieval type")
    
    assert qrel_type == run_type, f"Mismatch: qrels are {qrel_type}, but run is {run_type}"

    qrels = load_qrels(qrels_arg)
    run = load_run(run_arg)
    ranked_run = load_ranked_run(run_arg)

    results = evaluate_run(qrels, run, ranked_run)
    averages = average_metrics(results)
    print(f"{qrel_type.capitalize()} Retrieval Metrics:")
    for metric, value in averages.items():
        print(f"{metric}: {value:.4f}")