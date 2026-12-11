import json
from IanStJohncos487FinalProject.dense.WatClaimCheck.preprocess import normalize_text
from urllib.parse import urlparse
from pathlib import Path

def load_claims(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        claims = json.load(file)
    return claims

def extract_queries(claims):
    queries = []
    for entry in claims:
        metadata = entry["metadata"]
        metadata["id"]
        metadata["claim"]
        query_id = str(metadata["id"])
        query_text = metadata.get("claim") or ""
        query_text = normalize_text(query_text) 
        if not query_text:
            continue
        query = {
            "query_id": query_id,
            "query": query_text
        }
        queries.append(query)
    return queries

def is_valid_article_url(url):
    if not isinstance(url, str) or not url.strip():
        return False
    parsed = urlparse(url.strip())
    hostname = (parsed.hostname or "").lower()
    path = parsed.path.lower()
    if parsed.scheme not in ("http", "https") or not hostname:
       return False
    if (hostname == "facebook.com" or hostname.endswith(".facebook.com")) and path.startswith("/sharer/"):
        return False
    if (hostname == "twitter.com" or hostname.endswith(".twitter.com")) and path.startswith("/intent/"):
        return False
    if (hostname == "tumblr.com" or hostname.endswith(".tumblr.com")) and path.startswith("/widgets/share/"):
        return False
    return True

def extract_article_mapping(claims):
    article_mapping = {}
    for entry in claims:
        metadata = entry["metadata"]
        claim_id = str(metadata["id"])
        premise_articles = metadata.get("premise_articles") or {}
        for url, filename in premise_articles.items():
            if not is_valid_article_url(url):
                continue
            article_id = Path(filename).stem
            


if __name__ == "__main__":
    claim_path = "../dataset/WatClaimCheck_dataset/valid.json"
    claims = load_claims(claim_path)

    premise_articles = claims[0]["metadata"]["premise_articles"]

    for url, filename in premise_articles.items():
        print(filename, is_valid_article_url(url))