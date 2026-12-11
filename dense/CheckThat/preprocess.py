"""Preprocesses the data for the ColBERT search model, builds the needed collection and metadata files"""
import argparse
import json
import csv
from transformers import AutoTokenizer
from pathlib import Path
from tqdm import tqdm


def load_publications(file_path):
    with open(file_path, 'r', encoding="utf-8") as file:
        data = json.load(file)
    return data

def process_publication(publication, tokenizer, chunk_size=220, overlap=40, max_content_tokens=253):
    records = []
    publication_id = str(publication["pubkey"])
    title = publication.get("title") or ""
    abstract = publication.get("abstract") or ""
    text = f"{title} {abstract}"
    text = normalize_text(text)
    if not text:
        return records
    passages = split_article(text, tokenizer, chunk_size=chunk_size, overlap=overlap, max_content_tokens=max_content_tokens)
    for passage_index, passage in enumerate(passages):
        passage_id = f"{publication_id}_{passage_index}"
        record = {
            "passage_id": passage_id,
            "publication_id": publication_id,
            "text": passage
        }
        records.append(record)
    return records

def normalize_text(text):
    words = text.split()
    return " ".join(words)

def split_article(text, tokenizer, chunk_size=220, overlap=40, max_content_tokens=253):
    passages = []

    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunk size or overlap")
    if chunk_size > max_content_tokens:
        raise ValueError("Chunk size exceeds maximum content length")
    if not text.strip():
        return passages
    encoding = tokenizer(text, add_special_tokens=False, truncation=False, return_offsets_mapping=True, verbose=False)
    token_ids = encoding["input_ids"]
    offsets = encoding["offset_mapping"]
    stride = chunk_size - overlap
    for start in range(0, len(token_ids), stride):
        end = min(start + chunk_size, len(token_ids))
        original_start = offsets[start][0]
        original_end = offsets[end - 1][1]

        char_start = original_start
        char_end = original_end
        while char_start > 0 and not text[char_start - 1].isspace():
            char_start -= 1
        while char_end < len(text) and not text[char_end].isspace():
            char_end += 1
        passage = text[char_start:char_end]
        token_count = len(tokenizer.encode(passage, add_special_tokens=False, truncation=False, verbose=False))
        if token_count > max_content_tokens:
            passage = text[original_start:original_end]
            token_count = len(tokenizer.encode(passage, add_special_tokens=False, truncation=False, verbose=False))

            if token_count > max_content_tokens:
                raise ValueError(
                    f"Passage exceeds maximum content length after fallback: "
                    f"{token_count} tokens (maximum {max_content_tokens}). "
                    f"Token window: {start}:{end}"
                )
        passages.append(passage)
        if end >= len(token_ids):
            break
    return passages

def build_full_collection(publication_path, collection_path, metadata_path, tokenizer, chunk_size=220, overlap=40, sample_size=None, max_content_tokens=253):
    publications = load_publications(publication_path)
    if sample_size is not None:
        if sample_size < 0:
            raise ValueError("Sample size cannot be negative")
        publications = publications[:sample_size]
    doc_id = 0
    Path(collection_path).parent.mkdir(parents=True, exist_ok=True)
    Path(metadata_path).parent.mkdir(parents=True, exist_ok=True)
    with open (collection_path, "w", newline="", encoding="utf-8") as file:
        with open(metadata_path, "w", encoding="utf-8") as jsonl_file:
            writer = csv.writer(file, delimiter="\t")
            for publication in tqdm(publications, desc="Processing publications"):
                records = process_publication(
                    publication,
                    tokenizer,
                    chunk_size=chunk_size,
                    overlap=overlap,
                    max_content_tokens=max_content_tokens
                )
                for record in records:
                    passage_text = normalize_text(record["text"])      
                    if passage_text != "":
                        writer.writerow([doc_id, passage_text])
                        metadata = {
                            "doc_id": doc_id,
                            "passage_id": record["passage_id"],
                            "publication_id": record["publication_id"]
                        }
                        jsonl_file.write(json.dumps(metadata) + "\n")
                        doc_id += 1
    return doc_id

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess publications for ColBERT indexing")
        
    parser.add_argument("--data_dir", "-d", default="../../dataset/CheckThat/collection_data.json", help="Path to folder conatining .json file ")
    parser.add_argument("--collection_path", default="data/collection.tsv", help="Path for the collections output")
    parser.add_argument("--metadata_path", default="data/metadata.jsonl", help="Path to the metadata .jsonl output")
    parser.add_argument("--chunk_size", type=int, default=150, help="Target number of content tokens per passage")
    parser.add_argument("--overlap", type=int, default=40, help="Number of overlapping tokens between passages")
    parser.add_argument("--doc_maxlen", type=int, default=256, help="Maximum ColBERT document sequence length")
    parser.add_argument("--sample_size", type=int, default=None, help="Number of publications to process")

    args = parser.parse_args()

    data_dir = args.data_dir
    collection_path = args.collection_path
    metadata_path = args.metadata_path
    max_content_tokens = args.doc_maxlen - 3

    if not 4 <= args.doc_maxlen <= 512:
        parser.error("Document maximum length must be between 4 and 512")

    if not 0 < args.chunk_size <= max_content_tokens:
        parser.error("Chunk size must fit within the maximum content length")

    if not 0 <= args.overlap < args.chunk_size:
        parser.error("Overlap must be nonnegative and smaller than chunk size")

    tokenizer = AutoTokenizer.from_pretrained("colbert-ir/colbertv2.0", use_fast=True, clean_up_tokenization_spaces=False)

    total_passages = build_full_collection(data_dir, collection_path, metadata_path, tokenizer, chunk_size=args.chunk_size, 
                                           overlap=args.overlap, sample_size=args.sample_size, max_content_tokens=max_content_tokens)
    print("\nCollection statistics:")
    print("Chunk size:", args.chunk_size)
    print("Overlap:", args.overlap)
    print("Stride:", args.chunk_size - args.overlap)
    print("Document maximum length:", args.doc_maxlen)
    print("Maximum content tokens:", max_content_tokens)
    print("Total passages:", total_passages)