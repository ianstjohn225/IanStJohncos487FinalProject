"""Preprocesses the data for the ColBERT search model, builds the needed collection and metadata files"""
import argparse
import json
import csv
import re
import random
from transformers import AutoTokenizer
from collections import Counter
from pathlib import Path
from tqdm import tqdm


def load_publications(file_path):
    with open(file_path, 'r', encoding="utf-8") as file:
        data = json.load(file)
    return data

def process_publication(publication, tokenizer, chunk_size=220, overlap=40):
    records = []
    publication_id = str(publication["pubkey"])
    title = publication.get("title") or ""
    abstract = publication.get("abstract") or ""
    text = f"{title} {abstract}"
    text = normalize_text(text)
    if not text:
        return records
    passages = split_article(text, tokenizer, chunk_size=chunk_size, overlap=overlap)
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


def split_article(text, tokenizer, chunk_size=150, overlap=30, max_content_tokens=253):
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

def process_article(file_path, tokenizer, chunk_size=150, overlap=30):
    records = []
    # if not is_premise_article(file_path):
    #     return records
    fragments = load_publications(file_path)
    if not fragments:
        return records
    text = fragments
    if not text:
        return records
    passages = split_article(text, tokenizer, chunk_size=chunk_size, overlap=overlap)
    article_id = file_path.stem
    claim_id = article_id.split("_")[0]
    for passage_index, passage in enumerate(passages):
        passage_id = f"{article_id}_{passage_index}"
        record = {
            "passage_id": passage_id,
            "article_id": article_id,
            "claim_id": claim_id,
            "text": passage
        }
        records.append(record)
    return records

def process_paper(paper, collection, metadata, max_paragarphs):
    paper_id = paper.get("paper_id")
    paragraphs = paper.get("paragraphs", {})
    for paragraph_id, paragraph_text in paragraphs.items():
        if len(collection) >= max_paragarphs:
            break
        paragraph_text = normalize_text(paragraph_text)      
        if paragraph_text != "":
            collection.append(paragraph_text)
            metadata.append({
                "paragraph_id" : paragraph_id,
                "paper_id" : paper_id
            })

def build_collection(data_dir, max_paragraphs=None):
    collection = []
    metadata = []
    json_files = sorted(Path(data_dir).glob("*.json"))
    for file_path in json_files:
        paper = load_publications(file_path)
        process_paper(paper, collection, metadata, max_paragraphs)
    return collection, metadata

def build_full_collection(publication_path, collection_path, metadata_path, tokenizer, chunk_size=220, overlap=40, sample_size=None):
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
                    overlap=overlap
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

def save_collection(collection, output_path):
    with open (output_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, delimiter="\t")
        for index, paragraph in enumerate(collection):
            writer.writerow([index, paragraph])

def save_metadata(metadata, output_path):
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Perform search using ColBERT")
        
    parser.add_argument("--data_dir", "-d", default="../../dataset/CheckThat/collection_data.json", help="Path to folder conatining .json file ")
    parser.add_argument("--collection_path", default="data/collection.tsv", help="Path for the collections output")
    parser.add_argument("--metadata_path", default="data/metadata.jsonl", help="Path to the metadata .jsonl output")

    args = parser.parse_args()

    data_dir = args.data_dir
    collection_path = args.collection_path
    metadata_path = args.metadata_path

    tokenizer = AutoTokenizer.from_pretrained("colbert-ir/colbertv2.0", use_fast=True, clean_up_tokenization_spaces=False)

    build_full_collection(data_dir, collection_path, metadata_path, tokenizer)