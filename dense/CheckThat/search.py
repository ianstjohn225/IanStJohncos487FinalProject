"""Takes in an index and a query .json file and perfroms searches on those queries"""
import argparse
import os
import json
import csv
from colbert import Searcher
from colbert.infra import Run, RunConfig, ColBERTConfig

def load_metadata(metadata_path):
    metadata = []
    with open(metadata_path, 'r', encoding="utf-8") as file:
        for line in file:
            entry = json.loads(line)
            doc_id = entry["doc_id"]
            assert doc_id == len(metadata), "Metadata document IDs are out of order!"
            metadata.append(entry)
    return metadata

def load_queries(query_path):
    queries = {}
    with open(query_path, 'r', encoding="utf-8") as file:
        data = json.load(file)
        for entry in data:
            query_id = entry["query_id"]
            query_text = entry["query"]
            queries[query_id] = query_text
    return queries

def load_searcher(index_name):
    search_config = ColBERTConfig()
    return Searcher(index = index_name, config = search_config)

def aggregate_papers(paragraph_results, k=100):
    paper_scores = {}
    for entry in paragraph_results:
        paper_id = entry["paper_id"]
        score = entry["score"]
        if paper_id not in paper_scores:
            paper_scores[paper_id] = score
        else:
            paper_scores[paper_id] = max(paper_scores[paper_id], score)
    sorted_papers = sorted(paper_scores.items(), key=lambda item: item[1], reverse=True)
    ranked_papers = []
    for rank, (paper_id, score) in enumerate(sorted_papers[:k], start=1):
        paper_rank = {
            "paper_id" : paper_id,
            "rank" : rank,
            "score" : score
        }
        ranked_papers.append(paper_rank)
    return ranked_papers

    

def search_query(searcher, query, metadata, k=100):
    pids, ranks, scores = searcher.search(query, k=k)
    results = []
    for pid, rank, score in zip(pids, ranks, scores):
        assert 0 <= pid < len(metadata)
        entry = metadata[pid]
        paragraph_id = entry["paragraph_id"]
        paper_id = entry["paper_id"]
        result = {
            "paragraph_id" : paragraph_id,
            "paper_id" : paper_id,
            "rank" : rank,
            "score" : score
        }
        results.append(result)
    assert all(
        results[i]["rank"] < results[i + 1]["rank"]
        for i in range(len(results) - 1)
    )
    return results

def search_queries(queries, index_name, metadata_path, candidate_k=1000, k=100):
    run_config = RunConfig(nranks=1, experiment="dense_retrieval")
    with Run().context(run_config):
        searcher = load_searcher(index_name)
        metadata = load_metadata(metadata_path)
        paragraph_results = {}
        paper_results = {}
        for query_id, query_text in queries.items():
            candidates = search_query(searcher, query_text, metadata, candidate_k)            
            paragraph_results[query_id] = candidates[:k]
            paper_results[query_id] = aggregate_papers(candidates, k)
        return paragraph_results, paper_results

def save_trec_results(all_results, output_path, run_id, id_field = "paragraph_id"):
    with open(output_path, "w", newline = "", encoding = "utf-8") as file:
        writer = csv.writer(file, delimiter = "\t")
        for query_id, results in all_results.items():
            for result in results:
                writer.writerow([query_id, "Q0", result[id_field], 
                                result["rank"], result["score"], run_id])

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Perform search using ColBERT")
    
    parser.add_argument("--query_path", "-q", default="/mnt/netstore1_datasets/IR26/Study.json", help="Path to .json file containing queries")
    parser.add_argument("--index_name", "-i", default="colbert_full", help="Name of the model index")
    parser.add_argument("--metadata_path", default="data/metadata_full.jsonl", help="Path to the metadata .jsonl file")
    parser.add_argument("--candidate_k", default=1000, help="Number of initially retrieved paragraphs")
    parser.add_argument("--k", default=100, help="Number of returned paragraphs/papers")

    args = parser.parse_args()
    assert(args.candidate_k > args.k), "Candidate_k must be greater than K"
    queries = load_queries(args.query_path)
    print("Queries loaded:", len(queries)) 
    query_filename = os.path.basename(args.query_path)
    query_name = os.path.splitext(query_filename)[0].lower()
    assert query_name in ("study", "test"), "Query file must be Study.json or Test.json"

    paragraph_results, paper_results = search_queries(queries, args.index_name, args.metadata_path, args.candidate_k, args.k)

    paragraph_output = f"Retrieval Results/WOMM_paragraph_dense_{query_name}.tsv"
    paper_output = f"Retrieval Results/WOMM_paper_dense_{query_name}.tsv"

    save_trec_results(paragraph_results, paragraph_output, "colbertv2", id_field="paragraph_id")
    save_trec_results(paper_results, paper_output, "colbertv2", id_field="paper_id")