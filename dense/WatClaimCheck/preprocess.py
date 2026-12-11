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

BOILERPLATE = {
    "contact us",
    "home",
    "privacy policy",
    "news",
    "about us",
    "twitter",
    "facebook",
    "search",
    "menu",
    "instagram",
    "about",
    "careers",
    "contact",
    "follow us",
    "newsletters",
    "newsletter",
    "skip to main content",
    "skip to content",
    "[img]",
    "[ submit ]",
    "[ ]",
    "advertisement",
    "sign in",
    "login",
    "subscribe",
    "advanced search"
}
BOILERPLATE_PREFIXES = (
    "link:",
    "share on facebook",
    "share on twitter",
    "around the web",
    "powered by taboola",
    "subscribe to our newsletter",
    "get a sneak peek"
)

def load_article(file_path):
    with open(file_path, 'r', encoding="utf-8") as file:
        data = json.load(file)
    return data

def is_premise_article(file_path):
    parts = file_path.stem.split("_")
    return len(parts) == 2 and all(part.isdigit() for part in parts)

def normalize_text(text):
    words = text.split()
    return " ".join(words)

def count_fragments(data_dir, sample_size=1000):
    fragment_counts = Counter()
    json_files = sorted(Path(data_dir).glob("*.json"))
    premise_files = [file_path for file_path in json_files if is_premise_article(file_path)]
    rng = random.Random(42)

    sample_files = rng.sample(premise_files, min(sample_size, len(premise_files)))
    
    for file in sample_files:
        fragments = load_article(file)
        unique_fragments = set()
        for fragment in fragments:            
            fragment = normalize_text(fragment).lower()
            if not fragment:
                continue
            unique_fragments.add(fragment)
        fragment_counts.update(unique_fragments)
    return fragment_counts

def clean_article(fragments):
    cleaned = []
    for fragment in fragments:
        for line in fragment.splitlines():
            line = normalize_text(line)
            comparison = line.lower().lstrip("* ").strip()
            if not comparison:
                continue
            if comparison in BOILERPLATE:
                continue
            if comparison.startswith(BOILERPLATE_PREFIXES):
                continue
            if re.fullmatch(r"[_\-*|]+", comparison):
                continue 
            if re.fullmatch(r"_+\s*\[\s*submit\s*\]", comparison):
                continue
            cleaned.append(line)        
    return " ".join(cleaned)

def split_article(text, tokenizer, chunk_size=150, overlap=30):
    passages = []

    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunk size or overlap")
    if not text.strip():
        return passages
    encoding = tokenizer(text, add_special_tokens=False, truncation=False, return_offsets_mapping=True, verbose=False)
    token_ids = encoding["input_ids"]
    offsets = encoding["offset_mapping"]
    stride = chunk_size - overlap
    for start in range(0, len(token_ids), stride):
        end = min(start + chunk_size, len(token_ids))
        char_start = offsets[start][0]
        while char_start > 0 and not text[char_start - 1].isspace():
            char_start -= 1
        char_end = offsets[end - 1][1]
        while char_end < len(text) and not text[char_end].isspace():
            char_end += 1
        passage = text[char_start:char_end]
        passages.append(passage)
        if end >= len(token_ids):
            break
    return passages

def process_article(file_path, tokenizer, chunk_size=150, overlap=30):
    records = []
    if not is_premise_article(file_path):
        return records
    fragments = load_article(file_path)
    if not fragments:
        return records
    text = clean_article(fragments)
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
        paper = load_article(file_path)
        process_paper(paper, collection, metadata, max_paragraphs)
    return collection, metadata

def build_full_collection(data_dir, collection_path, metadata_path, tokenizer, chunk_size=150, overlap=30, sample_size=None):
    json_files = sorted(Path(data_dir).glob("*.json"))
    premise_files = [file_path for file_path in json_files if is_premise_article(file_path)]
    if sample_size is not None:
        premise_files = premise_files[:sample_size]
    doc_id = 0
    Path(collection_path).parent.mkdir(parents=True, exist_ok=True)
    Path(metadata_path).parent.mkdir(parents=True, exist_ok=True)
    with open (collection_path, "w", newline="", encoding="utf-8") as file:
        with open(metadata_path, "w", encoding="utf-8") as jsonl_file:
            writer = csv.writer(file, delimiter="\t")
            for file_path in tqdm(premise_files, desc="Processing articles"):
                records = process_article(
                    file_path,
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
                            "article_id": record["article_id"],
                            "claim_id": record["claim_id"]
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
    tokenizer = AutoTokenizer.from_pretrained("colbert-ir/colbertv2.0", clean_up_tokenization_spaces=False)
    # parser = argparse.ArgumentParser(description="Perform search using ColBERT")
        
    # parser.add_argument("--data_dir", "-d", default="/mnt/netstore1_datasets/IR26/JSON Files", help="Path to folder conatining .json file ")
    # parser.add_argument("--collection_path", default="data/collection_full.tsv", help="Path for the collections output")
    # parser.add_argument("--metadata_path", default="data/metadata_full.jsonl", help="Path to the metadata .jsonl output")

    # args = parser.parse_args()

    # data_dir = args.data_dir
    # collection_path = args.collection_path
    # metadata_path = args.metadata_path

    # build_full_collection(data_dir, collection_path, metadata_path)


    # data_dir = Path(
    #     "../dataset/WatClaimCheck_dataset/articles"
    # )
    # total_passages = build_full_collection(
    #     data_dir,
    #     "data/collection_sample.tsv",
    #     "data/metadata_sample.jsonl",
    #     tokenizer,
    #     sample_size=10
    # )

    # print("Total passages:", total_passages)

    max_tokens = 0
    oversized_passages = 0

    with open("data/collection_sample.tsv", "r", encoding="utf-8") as file:
        for line in file:
            doc_id, text = line.rstrip("\n").split("\t", 1)

            token_count = len(tokenizer.encode(
                text,
                add_special_tokens=False,
                truncation=False,
                verbose=False
            ))

            max_tokens = max(max_tokens, token_count)

            if token_count > 177:
                oversized_passages += 1

    print("Maximum passage token count:", max_tokens)
    print("Oversized passages:", oversized_passages)