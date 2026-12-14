"""Takes in an index and a query .json file and perfroms searches on those queries"""
import argparse
import os
import json
import csv
from colbert import Searcher
from colbert.infra import Run, RunConfig, ColBERTConfig
from tqdm import tqdm
from pathlib import Path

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

def load_searcher(index_name, query_maxlen=96):
    search_config = ColBERTConfig(query_maxlen=query_maxlen)
    return Searcher(index = index_name, config = search_config)

def aggregate_publications(passage_results, k=5):
    publication_scores = {}
    for entry in passage_results:
        publication_id = entry["publication_id"]
        score = entry["score"]
        if publication_id not in publication_scores:
            publication_scores[publication_id] = score
        else:
            publication_scores[publication_id] = max(publication_scores[publication_id], score)
    sorted_publications = sorted(publication_scores.items(), key=lambda item: item[1], reverse=True)
    ranked_publications = []
    for rank, (publication_id, score) in enumerate(sorted_publications[:k], start=1):
        publication_rank = {
            "publication_id" : publication_id,
            "rank" : rank,
            "score" : score
        }
        ranked_publications.append(publication_rank)
    return ranked_publications    

def search_query(searcher, query, metadata, k=100):
    pids, ranks, scores = adaptive_search(
        searcher,
        query,
        metadata,
        k=k,
        candidate_k=k,
        max_candidate_k=500
    )
    results = []
    for pid, rank, score in zip(pids, ranks, scores):
        assert 0 <= pid < len(metadata)
        entry = metadata[pid]
        passage_id = entry["passage_id"]
        publication_id = entry["publication_id"]
        result = {
            "doc_id": int(pid),
            "passage_id": passage_id,
            "publication_id": publication_id,
            "rank": rank,
            "score": score
        }
        results.append(result)
    assert all(
        results[i]["rank"] < results[i + 1]["rank"]
        for i in range(len(results) - 1)
    )
    return results

def search_queries(queries, index_name, metadata_path, candidate_k=100, k=5, query_maxlen=96):
    run_config = RunConfig(nranks=1, experiment="checkthat_dense")
    with Run().context(run_config):
        searcher = load_searcher(index_name, query_maxlen)
        print("Query max length:", searcher.config.query_maxlen)
        print("Document max length:", searcher.config.doc_maxlen)
        print("Candidate depth:", candidate_k)
        print("Publications returned:", k)
        metadata = load_metadata(metadata_path)
        publication_results = {}    
        for query_id, query_text in tqdm(queries.items(), desc="Searching queries"):
            candidates = search_query(searcher, query_text, metadata, candidate_k) 
            publication_results[query_id] = aggregate_publications(candidates, k)
            if len(publication_results[query_id]) < k:
                print(f"Warning: Query {query_id} returned fewer than {k} publications")
        return publication_results

def save_trec_results(all_results, output_path, run_id, id_field="publication_id"):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline = "", encoding = "utf-8") as file:
        writer = csv.writer(file, delimiter = "\t")
        for query_id, results in all_results.items():
            for result in results:
                writer.writerow([query_id, "Q0", result[id_field], 
                                result["rank"], result["score"], run_id])

def adaptive_search(
    searcher,
    query,
    metadata,
    k=5,
    candidate_k=50,
    max_candidate_k=500
):
    if not 0 < k <= candidate_k <= max_candidate_k:
        raise ValueError("Invalid candidate retrieval parameters")

    current_k = candidate_k

    while True:
        passage_ids, ranks, scores = searcher.search(
            query,
            k=current_k
        )

        unique_publications = set()

        for passage_id in passage_ids:
            publication_id = metadata[int(passage_id)][
                "publication_id"
            ]

            unique_publications.add(publication_id)

        # Enough distinct publications were retrieved
        if len(unique_publications) >= k:
            return passage_ids, ranks, scores

        # Prevent an infinite retrieval loop
        if current_k >= max_candidate_k:
            raise ValueError(
                f"Only {len(unique_publications)} unique "
                f"publications retrieved after searching "
                f"{current_k} candidate passages."
            )

        previous_k = current_k
        current_k = min(current_k * 2, max_candidate_k)

        # print(
        #     f"Adaptive retrieval: "
        #     f"{len(unique_publications)} unique publications "
        #     f"from {previous_k} candidates. "
        #     f"Increasing candidate depth to {current_k}."
        # )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Perform search using ColBERT")
    
    parser.add_argument("--query_path", "-q", default="data/en_dev_queries.json", help="Path to .json file containing queries")
    parser.add_argument("--index_name", "-i", default="checkthat_colbertv2", help="Name of the model index")
    parser.add_argument("--metadata_path", default="data/metadata.jsonl", help="Path to the metadata .jsonl file")
    parser.add_argument("--candidate_k", type=int, default=50, help="Number of initially retrieved paragraphs")
    parser.add_argument("--k", type=int, default=5, help="Number of returned paragraphs/papers")
    parser.add_argument("--query_maxlen", type=int, default=64, help="Max length of a query")
    parser.add_argument("--sample_size", type=int, default=None, help="Number of queries to search for testing")
    parser.add_argument("--output_path", default="Retrieval Results/en_dev_colbert.tsv", help="Output path for results")
    
    args = parser.parse_args()
    assert(args.candidate_k > args.k), "Candidate_k must be greater than K"
    queries = load_queries(args.query_path)
    if args.sample_size is not None:
        if args.sample_size <= 0:
            parser.error("Sample size must be positive")

        queries = dict(list(queries.items())[:args.sample_size])
    print("Queries loaded:", len(queries))    
    query_name = Path(args.query_path).stem.lower()
    query_name = query_name.removesuffix("_queries")
    if args.sample_size is not None:
        query_name += f"_sample{args.sample_size}"

    publication_results = search_queries(queries, args.index_name, args.metadata_path, args.candidate_k, args.k, query_maxlen=args.query_maxlen)

    publication_output = (f"Retrieval Results/{query_name}_colbert.tsv")
    # publication_output = (
    #     f"Retrieval Results/"
    #     f"CheckThat_publication_dense_{query_name}"
    #     f"_ql{args.query_maxlen}"
    #     f"_ck{args.candidate_k}"
    #     f"_{args.index_name}.tsv"
    # )

    save_trec_results(publication_results, publication_output, "colbertv2", id_field="publication_id")
    