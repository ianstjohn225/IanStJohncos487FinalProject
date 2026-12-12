import argparse
import json
import re
from pathlib import Path

VALID_VERDICTS = {
    "SUPPORTED",
    "REFUTED",
    "INSUFFICIENT EVIDENCE"
}

def load_answers(answer_path):
    with open(answer_path, "r", encoding="utf-8") as file:
        records = json.load(file)
        if not isinstance(records, list):
            raise ValueError("Answer file must contain a list of generation records")
        if not records:
            raise ValueError("Answer file contains no generation records")
        required_fields = {
            "query_id",
            "query",
            "evidence",
            "answer"
        }
        seen_query_ids = set()

        for index, record in enumerate(records):
            if not isinstance(record, dict):
                raise ValueError(f"Record {index} must be a dictionary")
            missing_fields = required_fields - set(record)
            if missing_fields:
                raise ValueError(f"Record {index} is missing required fields: "
                    f"{sorted(missing_fields)}")
            query_id = record["query_id"]
            if not isinstance(record["answer"], str):
                raise ValueError(f"Query {query_id} contains a non-string answer")
            if not isinstance(record["query"], str):
                raise ValueError(f"Query {query_id} contains non-string query text")
            if not isinstance(record["evidence"], list):
                raise ValueError(f"Query {query_id} contains an invalid evidence list")
            if not isinstance(query_id, str) or not query_id.strip():
                raise ValueError(f"Record {index} contains an invalid query ID")
            if query_id in seen_query_ids:
                raise ValueError(f"Duplicate query ID detected: {query_id}")
            seen_query_ids.add(query_id)
        return records

def extract_verdict(answer):
    pattern = r"^[ \t]*Verdict:[ \t]*([^\r\n]+)"
    match = re.search(pattern,
        answer,
        flags=re.IGNORECASE | re.MULTILINE)
    if match is None:
        return None
    verdict = match.group(1)
    verdict = " ".join(verdict.split()).upper()
    return verdict

def extract_sections(answer):
    sections = {
        "verdict": None,
        "explanation": None,
        "limitations": None
    }
    pattern = (r"^[ \t]*(Verdict|Explanation|Limitations):[ \t]*"
        r"(.*?)"
        r"(?=^[ \t]*(?:Verdict|Explanation|Limitations):|\Z)")
    matches = re.finditer(pattern,
        answer,
        flags=re.IGNORECASE | re.MULTILINE | re.DOTALL)
    for match in matches:
        section_name = match.group(1).lower()
        section_text = match.group(2).strip()
        if section_text:
            sections[section_name] = section_text
        if section_text and sections[section_name] is None:
            sections[section_name] = section_text
    sections["verdict"] = extract_verdict(answer)
    return sections

def extract_citations(answer):
    citations = []
    pattern = (r"\[Source[ \t]+(\d+)\]"
        r"|"
        r"\bSource[ \t]+(\d+)\b")
    matches = re.finditer(pattern,
        answer,
        flags=re.IGNORECASE)
    for match in matches:
        bracketed = match.group(1) is not None
        if bracketed:
            source_number = match.group(1)
        else:
            source_number = match.group(2)
        source_id = f"Source {source_number}"
        citation = {
            "source_id": source_id,
            "bracketed": bracketed
        }
        citations.append(citation)
    return citations

def evaluate_structure(answer, max_words=150):
    if max_words <= 0:
        raise ValueError("Maximum word count must be positive")
    
    sections = extract_sections(answer)
    verdict = sections["verdict"]
    explanation = sections["explanation"]
    limitations = sections["limitations"]

    nonempty_answer = bool(answer.strip())
    verdict_present = bool(verdict)
    valid_verdict = verdict in VALID_VERDICTS
    explanation_present = bool(explanation)
    limitations_present = bool(limitations)
    complete_structure = all([
        verdict_present,
        explanation_present,
        limitations_present
    ])
    word_count = len(answer.split())
    within_word_limit = nonempty_answer and word_count < max_words
    metrics = {
        "nonempty_answer": nonempty_answer,
        "verdict_present": verdict_present,
        "valid_verdict": valid_verdict,
        "explanation_present": explanation_present,
        "limitations_present": limitations_present,
        "complete_structure": complete_structure,
        "word_count": word_count,
        "within_word_limit": within_word_limit
    }
    return metrics

def evaluate_citations(answer, evidence):
    citations = extract_citations(answer)
    available_sources = {
        entry["source_id"]
        for entry in evidence
    }
    valid_citation_count = 0
    invalid_citation_count = 0
    bracketed_citation_count = 0

    cited_sources = set()
    for citation in citations:
        source_id = citation["source_id"]
        if source_id in available_sources:
            valid_citation_count += 1
            cited_sources.add(source_id)
        else:
            invalid_citation_count += 1
        if citation["bracketed"]:
            bracketed_citation_count += 1
    citation_count = len(citations)
    citation_present = citation_count > 0
    if citation_count > 0:
        citation_validity = valid_citation_count / citation_count
    else:
        citation_validity = None
    if citation_count > 0:
        citation_format_compliance = (bracketed_citation_count / citation_count)
    else:
        citation_format_compliance = None
    unique_cited_sources = len(cited_sources)

    if available_sources:
        source_utilization = (unique_cited_sources / len(available_sources))
    else:
        source_utilization = None
    metrics = {
        "citation_present": citation_present,
        "citation_count": citation_count,
        "valid_citation_count": valid_citation_count,
        "invalid_citation_count": invalid_citation_count,
        "bracketed_citation_count": bracketed_citation_count,
        "unique_cited_sources": unique_cited_sources,
        "citation_validity": citation_validity,
        "citation_format_compliance": citation_format_compliance,
        "source_utilization": source_utilization
    }
    return metrics

def evaluate_generation(records, max_words=150):
    results = {}
    for record in records:
        query_id = record["query_id"]
        answer = record["answer"]
        evidence = record["evidence"]
        structure_metrics = evaluate_structure(answer, max_words=max_words)
        citation_metrics = evaluate_citations(answer, evidence)
        metrics = {
            **structure_metrics,
            **citation_metrics
        }
        results[query_id] = metrics
    return results


def average_metrics(results):
    averages = {}

    if not results:
        return averages
    metric_names = next(iter(results.values())).keys()
    for metric in metric_names:
        values = [
            query_metrics[metric]
            for query_metrics in results.values()
            if query_metrics[metric] is not None
        ]
        if values:
            averages[metric] = sum(values) / len(values)
        else:
            averages[metric] = None
    return averages

def save_evaluation(results, averages, output_path):
    evaluation = {
        "queries_evaluated": len(results),
        "aggregate_metrics": averages,
        "per_query_metrics": results
    }

    Path(output_path).parent.mkdir(        parents=True,
        exist_ok=True
    )

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(evaluation, file, indent=2, ensure_ascii=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate evidence-grounded scientific answers")

    parser.add_argument("--answer_path", default="Generation Results/en_dev_answers.json", help="Path to the generated answers JSON file")
    parser.add_argument("--max_words", type=int, default=150, help="The max number of words")
    parser.add_argument("--output_path", default="Evaluation Results/en_dev_evaluation.json", help="Path to save retrieved evidence")

    args = parser.parse_args()

    if args.max_words <= 0:
        parser.error("Maximum word count must be positive")

    records = load_answers(args.answer_path)

    results = evaluate_generation(records, max_words=args.max_words)

    averages = average_metrics(results)

    answer_name = Path(args.answer_path).stem
    output_path = args.output_path

    if output_path is None:
        output_path = (f"Evaluation Results/"
            f"{answer_name}_evaluation.json")

    save_evaluation(results, averages, output_path)

    print("Queries evaluated:", len(results))

    print("\nAggregate generation metrics:")

    for metric, value in averages.items():
        if value is None:
            print(f"{metric}: N/A")
        else:
            print(f"{metric}: {value:.4f}")

    print("\nEvaluation saved to:", output_path)