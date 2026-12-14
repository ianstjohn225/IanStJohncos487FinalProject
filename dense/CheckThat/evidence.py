import csv
import json
import argparse
from pathlib import Path
from tqdm import tqdm
from search import load_metadata
from search import (
    load_metadata,
    load_queries,
    load_searcher,
    adaptive_search,
    search_query
)
from colbert.infra import Run, RunConfig

def load_collection(collection_path):
    collection = []
    with open(collection_path, "r", encoding="utf-8", newline="") as file:
        reader = csv.reader(file, delimiter="\t")
        for doc_id, text in reader:
            doc_id = int(doc_id)
            if doc_id != len(collection):
                raise ValueError(
                    f"Collection document IDs are out of order: "
                    f"Expected {len(collection)}, but received {doc_id}."
            )
            collection.append(text)
    return collection

def select_evidence(passage_results, collection, k=5):
    best_passages = {}
    if k <= 0:
        raise ValueError("Number of evidence passages must be positive")
    for entry in passage_results:
        publication_id = entry["publication_id"]
        score = entry["score"]
        if publication_id not in best_passages:
            best_passages[publication_id] = entry
        elif score > best_passages[publication_id]["score"]:
            best_passages[publication_id] = entry
    sorted_passages = sorted(
        best_passages.values(),
        key=lambda entry: entry["score"],
        reverse=True
    )
    evidence = []
    for rank, entry in enumerate(sorted_passages[:k], start=1):
        doc_id = entry["doc_id"]
        if not 0 <= doc_id < len(collection):
            raise ValueError(
                f"Invalid document ID {doc_id}: "
                "document is outside the collection bounds."
            )
        text = collection[doc_id]
        record = {
            "source_id": f"Source {rank}",
            "doc_id": doc_id,
            "publication_id": entry["publication_id"],
            "passage_id": entry["passage_id"],
            "rank": rank,
            "score": float(entry["score"]),
            "text": text
        }
        evidence.append(record)
    return evidence

def retrieve_evidence(
    queries,
    index_name,
    metadata_path,
    collection_path,
    candidate_k=50,
    k=5,
    query_maxlen=64,
    max_candidate_k=500
):
    if k <= 0:
        raise ValueError(
            "Number of evidence passages must be positive"
        )

    if candidate_k < k:
        raise ValueError(
            "Candidate depth must be at least the number "
            "of requested evidence passages"
        )

    if max_candidate_k < candidate_k:
        raise ValueError(
            "Maximum candidate depth must be at least "
            "the initial candidate depth"
        )

    collection = load_collection(collection_path)
    metadata = load_metadata(metadata_path)

    if len(collection) != len(metadata):
        raise ValueError(
            f"Collection and metadata lengths do not match: "
            f"{len(collection)} passages and "
            f"{len(metadata)} metadata records."
        )

    run_config = RunConfig(
        nranks=1,
        experiment="checkthat_dense"
    )

    with Run().context(run_config):
        searcher = load_searcher(index_name, query_maxlen)

        all_evidence = []

        for query_id, query_text in tqdm(
            queries.items(),
            desc="Retrieving evidence"
        ):
            # Reset candidate depth for each query
            current_k = candidate_k

            # Adaptive candidate retrieval
            while True:
                candidates = search_query(
                    searcher,
                    query_text,
                    metadata,
                    k=current_k
                )

                evidence = select_evidence(
                    candidates,
                    collection,
                    k=k
                )

                # Enough distinct evidence passages found
                if len(evidence) >= k:
                    break

                # Maximum candidate depth reached
                if current_k >= max_candidate_k:
                    raise ValueError(
                        f"Query {query_id} returned only "
                        f"{len(evidence)} evidence passages "
                        f"at candidate depth {current_k}."
                    )

                # Increase candidate depth
                previous_k = current_k

                current_k = min(
                    current_k * 2,
                    max_candidate_k
                )

                tqdm.write(
                    f"Query {query_id}: Only "
                    f"{len(evidence)} evidence passages "
                    f"at candidate depth {previous_k}. "
                    f"Increasing depth to {current_k}."
                )

            # Construct the evidence record
            record = {
                "query_id": query_id,
                "query": query_text,
                "evidence": evidence
            }

            all_evidence.append(record)

        return all_evidence

def save_evidence(all_evidence, output_path):
    Path(output_path).parent.mkdir(
        parents=True,
        exist_ok=True
    )
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            all_evidence,
            file,
            indent=2,
            ensure_ascii=False
        )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Perform search using ColBERT")
        
    parser.add_argument("--query_path", "-q", default="data/en_dev_queries.json", help="Path to .json file containing queries")
    parser.add_argument("--index_name", "-i", default="checkthat_colbertv2_cs150", help="Name of the model index")
    parser.add_argument("--metadata_path", default="data/metadata.jsonl", help="Path to the metadata .jsonl file")
    parser.add_argument("--candidate_k", type=int, default=50, help="Number of initially retrieved paragraphs")
    parser.add_argument("--k", type=int, default=5, help="Number of returned paragraphs/papers")
    parser.add_argument("--query_maxlen", type=int, default=64, help="Max length of a query")
    parser.add_argument("--sample_size", type=int, default=None, help="Number of queries to search for testing")
    parser.add_argument("--collection_path", default="data/collection.tsv", help="Path to the indexed passage collection")
    parser.add_argument("--output_path", default="Evidence Results/en_dev_evidence.json", help="Path to save retrieved evidence")
    parser.add_argument(
    "--max_candidate_k",
    type=int,
    default=500,
    help="Maximum candidate depth for adaptive retrieval"
)

    args = parser.parse_args()
    queries = load_queries(args.query_path)

    print("Queries loaded:", len(queries))
    if args.sample_size is not None:
        if args.sample_size <= 0:
            parser.error("Sample size must be positive")

        queries = dict(
            list(queries.items())[:args.sample_size]
        )

    print("Queries to process:", len(queries))

    all_evidence = retrieve_evidence(
        queries,
        args.index_name,
        args.metadata_path,
        args.collection_path,
        candidate_k=args.candidate_k,
        k=args.k,
        query_maxlen=args.query_maxlen,
        max_candidate_k=args.max_candidate_k
    )
    query_name = Path(args.query_path).stem
    query_name = query_name.removesuffix("_queries")

    if args.sample_size is not None:
        query_name += f"_sample{args.sample_size}"

    output_path = args.output_path

    if output_path is None:
        output_path = (
            f"Evidence Results/"
            f"CheckThat_evidence_{query_name}"
            f"_ql{args.query_maxlen}"
            f"_ck{args.candidate_k}"
            f"_k{args.k}"
            f"_{args.index_name}.json"
        )

    save_evidence(all_evidence, output_path)
    print("\nEvidence retrieval statistics:")
    print("Queries processed:", len(all_evidence))

    total_passages = sum(
        len(record["evidence"])
        for record in all_evidence
    )

    print("Total evidence passages:", total_passages)

    if all_evidence:
        print(
            "Average passages per query:",
            total_passages / len(all_evidence)
        )

    print("Evidence saved to:", output_path)