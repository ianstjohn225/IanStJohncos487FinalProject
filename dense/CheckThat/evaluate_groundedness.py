import argparse
import json
import re
import torch

from pathlib import Path
from tqdm import tqdm

from evaluate_generation import (load_answers, extract_sections, extract_citations)

from transformers import (AutoTokenizer, AutoModelForSequenceClassification)

from evaluate_generation import (load_answers, extract_sections, extract_citations, average_metrics)

def load_nli_model(model_name="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli", device="cuda"):
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but is not available")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)

    model = model.to(device)
    model.eval()
    model.config.id2label

    return model, tokenizer

def predict_nli(premise, hypothesis, model, tokenizer, max_length=512):
    if not isinstance(premise, str) or not premise.strip():
        raise ValueError("Premise must contain nonempty text")
    if not isinstance(hypothesis, str) or not hypothesis.strip():
        raise ValueError("Hypothesis must contain nonempty text")
    if not 0 < max_length <= model.config.max_position_embeddings:
        raise ValueError(f"Maximum sequence length must be between 1 and "
            f"{model.config.max_position_embeddings}")
    device = next(model.parameters()).device
    inputs = tokenizer(premise, hypothesis, return_tensors="pt", truncation="only_first", max_length=max_length).to(device)
    with torch.inference_mode():
        outputs = model(**inputs)
        logits = outputs.logits
        probabilities = torch.softmax(logits, dim=-1)[0]
        scores = {}
        for index, probability in enumerate(probabilities):
            label = model.config.id2label[index].lower()
            scores[label] = probability.item()
        predicted_label = max(scores, key=scores.get)
        confidence = scores[predicted_label]
        result = {
            "label": predicted_label,
            "confidence": confidence,
            "scores": scores
        }
        return result

def extract_assertions(answer):
    sections = extract_sections(answer)
    assertions = []
    for section_name in ("explanation", "limitations"):
        section_text = sections[section_name]
        if not section_text:
            continue
        sentences = re.split(
            r"(?<!\bet al\.)(?<!\be\.g\.)(?<!\bi\.e\.)"
            r"(?<!\bFig\.)(?<!\bDr\.)(?<!\bMr\.)(?<!\bMs\.)"
            r"(?<=[.!?])\s+",
            section_text,
            flags=re.IGNORECASE)
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            citation_records = extract_citations(sentence)
            citations = list(dict.fromkeys(citation["source_id"] for citation in citation_records))
            cleaned_text = re.sub(r"\[Source[ \t]+\d+\]", "", sentence, flags=re.IGNORECASE)
            cleaned_text = " ".join(cleaned_text.split())
            cleaned_text = re.sub( r"\s+([.,!?;:])", r"\1", cleaned_text)
            if not cleaned_text or not any(char.isalnum() for char in cleaned_text):
                continue
            assertion = {
                "assertion_id": len(assertions) + 1,
                "section": section_name,
                "original_text": sentence,
                "text": cleaned_text,
                "citations": citations
            }
            assertions.append(assertion)
    return assertions

def evaluate_assertion(assertion, evidence, model, tokenizer, threshold=0.8, max_length=512):
    if not 0 < threshold <= 1:
        raise ValueError(
            "NLI confidence threshold must be greater "
            "than 0 and at most 1")
    predictions = []
    supporting_sources = []
    contradicting_sources = []
    hypothesis = assertion["text"]
    for entry in evidence:
        source_id = entry["source_id"]
        premise = entry["text"]
        prediction = predict_nli(premise, hypothesis, model, tokenizer, max_length=max_length)
        record = {
            "source_id": source_id,
            "publication_id": entry["publication_id"],
            "passage_id": entry["passage_id"],
            "label": prediction["label"],
            "confidence": prediction["confidence"],
            "scores": prediction["scores"]
        }
        predictions.append(record)
        if (prediction["label"] == "entailment" and prediction["confidence"] >= threshold):
            supporting_sources.append(source_id)
        elif (prediction["label"] == "contradiction" and prediction["confidence"] >= threshold):
            contradicting_sources.append(source_id)
    if not predictions:
        assessment = "no_evidence"
    elif supporting_sources and contradicting_sources:
        assessment = "conflicting"
    elif supporting_sources:
        assessment = "supported"
    elif contradicting_sources:
        assessment = "contradicted"
    else:
        assessment = "unsupported"
    max_entailment = max((prediction["scores"]["entailment"] for prediction in predictions), default=None)
    max_contradiction = max((prediction["scores"]["contradiction"] for prediction in predictions), default=None)
    result = {
        **assertion,
        "assessment": assessment,
        "supporting_sources": supporting_sources,
        "contradicting_sources": contradicting_sources,
        "max_entailment": max_entailment,
        "max_contradiction": max_contradiction,
        "predictions": predictions
    }
    return result

def evaluate_groundedness(answer, evidence, model, tokenizer, threshold=0.8, max_length=512):
    assertions = extract_assertions(answer)
    evaluated_assertions = []
    for assertion in assertions:
        result = evaluate_assertion(assertion, evidence, model, tokenizer, threshold=threshold, max_length=max_length)
        evaluated_assertions.append(result)
    counts = {
        "supported": 0,
        "contradicted": 0,
        "unsupported": 0,
        "conflicting": 0,
        "no_evidence": 0
    }
    for assertion in evaluated_assertions:
        assessment = assertion["assessment"]
        counts[assessment] += 1
    assertion_count = len(evaluated_assertions)
    assert sum(counts.values()) == assertion_count, (
        "Assessment counts do not match the total assertion count"
    )
    rates = {
        category: count / assertion_count
        if assertion_count > 0 else None
        for category, count in counts.items()
    }
    section_metrics = {}
    for section in ("explanation", "limitations"):
        section_assertions = [
            assertion
            for assertion in evaluated_assertions
            if assertion["section"] == section
        ]
        section_count = len(section_assertions)
        supported_count = sum(
            assertion["assessment"] == "supported"
            for assertion in section_assertions
        )
        section_support_rate = (
            supported_count / section_count
            if section_count > 0 else None
        )
        section_metrics[section] = {
            "assertion_count": section_count,
            "supported_count": supported_count,
            "support_rate": section_support_rate
        }
    metrics = {
        "assertion_count": assertion_count,
        "supported_count": counts["supported"],
        "contradicted_count": counts["contradicted"],
        "unsupported_count": counts["unsupported"],
        "conflicting_count": counts["conflicting"],
        "no_evidence_count": counts["no_evidence"],
        "support_rate": rates["supported"],
        "contradiction_rate": rates["contradicted"],
        "unsupported_rate": rates["unsupported"],
        "conflict_rate": rates["conflicting"],
        "no_evidence_rate": rates["no_evidence"]
    }
    result = {
        "metrics": metrics,
        "section_metrics": section_metrics,
        "assertions": evaluated_assertions
    }
    return result

def evaluate_citation_support(evaluated_assertions):
    assertion_count = len(evaluated_assertions)

    cited_assertion_count = 0
    supported_cited_assertion_count = 0

    citation_pair_count = 0
    supported_citation_count = 0
    contradicted_citation_count = 0
    unsupported_citation_count = 0
    invalid_citation_count = 0

    citation_results = []

    for assertion in evaluated_assertions:
        citations = assertion["citations"]

        supporting_sources = set(
            assertion["supporting_sources"]
        )

        contradicting_sources = set(
            assertion["contradicting_sources"]
        )

        available_sources = {
            prediction["source_id"]
            for prediction in assertion["predictions"]
        }

        if citations:
            cited_assertion_count += 1

        has_supporting_citation = False

        # Evaluate each citation associated with the assertion
        for source_id in citations:
            citation_pair_count += 1

            if source_id not in available_sources:
                assessment = "invalid"
                invalid_citation_count += 1

            elif source_id in supporting_sources:
                assessment = "supported"
                supported_citation_count += 1
                has_supporting_citation = True

            elif source_id in contradicting_sources:
                assessment = "contradicted"
                contradicted_citation_count += 1

            else:
                assessment = "unsupported"
                unsupported_citation_count += 1

            citation_result = {
                "assertion_id": assertion["assertion_id"],
                "section": assertion["section"],
                "source_id": source_id,
                "assessment": assessment
            }

            citation_results.append(citation_result)

        # Count each supported cited assertion only once
        if has_supporting_citation:
            supported_cited_assertion_count += 1

    # Validate consistency after both loops finish
    assert citation_pair_count == (
        supported_citation_count
        + contradicted_citation_count
        + unsupported_citation_count
        + invalid_citation_count
    ), "Citation assessment counts do not match total citation pairs"

    assert len(citation_results) == citation_pair_count, (
        "Number of citation results does not match total citation pairs"
    )

    assert (
        0 <= supported_cited_assertion_count
        <= cited_assertion_count
        <= assertion_count
    ), "Invalid assertion citation counts"

    # Calculate citation metrics
    citation_precision = (
        supported_citation_count / citation_pair_count
        if citation_pair_count > 0 else None
    )

    citation_recall = (
        supported_cited_assertion_count / assertion_count
        if assertion_count > 0 else None
    )

    assertion_citation_presence = (
        cited_assertion_count / assertion_count
        if assertion_count > 0 else None
    )

    metrics = {
        "assertion_count": assertion_count,
        "cited_assertion_count": cited_assertion_count,
        "supported_cited_assertion_count":
            supported_cited_assertion_count,
        "citation_pair_count": citation_pair_count,
        "supported_citation_count": supported_citation_count,
        "contradicted_citation_count": contradicted_citation_count,
        "unsupported_citation_count": unsupported_citation_count,
        "invalid_citation_count": invalid_citation_count,
        "citation_precision": citation_precision,
        "citation_recall": citation_recall,
        "assertion_citation_presence": assertion_citation_presence
    }

    return {
        "metrics": metrics,
        "citations": citation_results
    }

def evaluate_answers(records, model, tokenizer, threshold=0.8, max_length=512):
    results = {}
    for record in tqdm(records, desc="Evaluating groundedness"):
        query_id = record["query_id"]
        query = record["query"]
        answer = record["answer"]
        evidence = record["evidence"]
        groundedness = evaluate_groundedness(answer, evidence, model, tokenizer, threshold=threshold, max_length=max_length)
        citation_support = evaluate_citation_support(
            groundedness["assertions"]
        )
        result = {
            "query_id": query_id,
            "query": query,
            "answer": answer,
            "evidence": evidence,
            "groundedness_metrics": groundedness["metrics"],
            "section_metrics": groundedness["section_metrics"],
            "citation_metrics": citation_support["metrics"],
            "assertions": groundedness["assertions"],
            "citation_assessments": citation_support["citations"]
        }
        results[query_id] = result
    return results

def aggregate_groundedness_metrics(results):
    groundedness_results = {query_id: result["groundedness_metrics"] for query_id, result in results.items()}
    macro_groundedness = average_metrics(groundedness_results)

    citation_results = {query_id: result["citation_metrics"] for query_id, result in results.items()}

    macro_citations = average_metrics(citation_results)

    groundedness_counts = {
        "assertion_count": 0,
        "supported_count": 0,
        "contradicted_count": 0,
        "unsupported_count": 0,
        "conflicting_count": 0,
        "no_evidence_count": 0
    }

    for result in results.values():
        metrics = result["groundedness_metrics"]
        for metric in groundedness_counts:
            groundedness_counts[metric] += metrics[metric]
    total_assertions = groundedness_counts["assertion_count"]
    micro_groundedness = {
        **groundedness_counts,

        "support_rate": safe_divide(
            groundedness_counts["supported_count"],
            total_assertions
        ),

        "contradiction_rate": safe_divide(
            groundedness_counts["contradicted_count"],
            total_assertions
        ),

        "unsupported_rate": safe_divide(
            groundedness_counts["unsupported_count"],
            total_assertions
        ),

        "conflict_rate": safe_divide(
            groundedness_counts["conflicting_count"],
            total_assertions
        ),

        "no_evidence_rate": safe_divide(
            groundedness_counts["no_evidence_count"],
            total_assertions
        )
    }
    citation_counts = {
        "assertion_count": 0,
        "cited_assertion_count": 0,
        "supported_cited_assertion_count": 0,
        "citation_pair_count": 0,
        "supported_citation_count": 0,
        "contradicted_citation_count": 0,
        "unsupported_citation_count": 0,
        "invalid_citation_count": 0
    }
    for result in results.values():
        metrics = result["citation_metrics"]

        for metric in citation_counts:
            citation_counts[metric] += metrics[metric]
    micro_citations = {
        **citation_counts,

        "citation_precision": safe_divide(
            citation_counts["supported_citation_count"],
            citation_counts["citation_pair_count"]
        ),

        "citation_recall": safe_divide(
            citation_counts["supported_cited_assertion_count"],
            citation_counts["assertion_count"]
        ),

        "assertion_citation_presence": safe_divide(
            citation_counts["cited_assertion_count"],
            citation_counts["assertion_count"]
        )
    }
    section_metrics = {}
    for section in ("explanation", "limitations"):
        section_count = sum(
            result["section_metrics"][section]["assertion_count"]
            for result in results.values()
        )
        supported_count = sum(
            result["section_metrics"][section]["supported_count"]
            for result in results.values()
        )
        section_metrics[section] = {
            "assertion_count": section_count,
            "supported_count": supported_count,
            "support_rate": safe_divide(
                supported_count,
                section_count
            )
        }
    assert groundedness_counts["assertion_count"] == (
        citation_counts["assertion_count"]
    ), "Groundedness and citation assertion counts do not match"

    assert sum(
        metrics["assertion_count"]
        for metrics in section_metrics.values()
    ) == total_assertions, (
        "Section assertion counts do not match total assertions"
    )

    assert sum(
        metrics["supported_count"]
        for metrics in section_metrics.values()
    ) == groundedness_counts["supported_count"], (
        "Section supported counts do not match total supported assertions"
    )

    assert set(section_metrics) == {
        "explanation", "limitations"
    }, "Missing section-level metrics"
    return {
        "queries_evaluated": len(results),

        "macro_groundedness": macro_groundedness,
        "micro_groundedness": micro_groundedness,

        "macro_citations": macro_citations,
        "micro_citations": micro_citations,

        "section_metrics": section_metrics
    }

def safe_divide(numerator, denominator):
    return (numerator / denominator if denominator > 0 else None)

def save_groundedness_results(results, aggregates, output_path):
    evaluation = {
        "aggregate_metrics": aggregates,
        "per_query_results": results
    }
    Path(output_path).parent.mkdir(
        parents=True,
        exist_ok=True
    )
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            evaluation,
            file,
            indent=2,
            ensure_ascii=False
        )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate scientific answer groundedness using NLI")

    parser.add_argument("--answer_path", default="Generation Results/en_dev_answers.json", help="Path to the generated answers JSON file")
    parser.add_argument("--model_name", default="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli", help="Name of NLI Model")
    parser.add_argument("--device", default="cuda", help="The name of the device")
    parser.add_argument("--threshold", type=float, default=0.8, help="Minimum NLI confidence for accepting evidence support")
    parser.add_argument("--max_length", type=int, default=512, help=" ")
    parser.add_argument("--sample_size", type=int, default=None, help=" ")
    parser.add_argument("--output_path", default="Groundedness Results/en_dev_groundedness.json", help=" ")

    args = parser.parse_args()

    if not 0 < args.threshold <= 1:
        parser.error("Threshold must be greater than 0 and at most 1")

    if args.max_length <= 0:
        parser.error("Maximum sequence length must be positive")

    if args.sample_size is not None and args.sample_size <= 0:
        parser.error("Sample size must be positive")

    records = load_answers(args.answer_path)

    print("Answers loaded:", len(records))

    if args.sample_size is not None:
        records = records[:args.sample_size]

    print("Answers to evaluate:", len(records))

    model, tokenizer = load_nli_model(
        model_name=args.model_name,
        device=args.device
    )

    if args.max_length > model.config.max_position_embeddings:
        parser.error(
            f"Maximum sequence length exceeds model capacity "
            f"({model.config.max_position_embeddings})"
        )

    results = evaluate_answers(
        records,
        model,
        tokenizer,
        threshold=args.threshold,
        max_length=args.max_length
    )

    aggregates = aggregate_groundedness_metrics(results)

    aggregates["configuration"] = {
        "answer_path": args.answer_path,
        "model_name": args.model_name,
        "threshold": args.threshold,
        "max_length": args.max_length,
        "sample_size": args.sample_size,
        "device": args.device
    }

    answer_name = Path(args.answer_path).stem
    model_name = args.model_name.split("/")[-1]

    if args.sample_size is not None:
        answer_name += f"_sample{args.sample_size}"

    output_path = args.output_path

    if output_path is None:
        output_path = (
            f"Groundedness Results/"
            f"{answer_name}_{model_name}"
            f"_th{args.threshold}"
            f"_ml{args.max_length}.json"
        )

    save_groundedness_results(
        results,
        aggregates,
        output_path
    )

    print("\nGroundedness evaluation statistics:")
    print("Model:", args.model_name)
    print("Threshold:", args.threshold)
    print("Queries evaluated:", len(results))

    for category in (
        "macro_groundedness",
        "micro_groundedness",
        "macro_citations",
        "micro_citations"
    ):
        print(f"\n{category}:")

        for metric, value in aggregates[category].items():
            if value is None:
                print(f"{metric}: N/A")
            else:
                print(f"{metric}: {value:.4f}")

    print("\nSection metrics:")
    print(json.dumps(aggregates["section_metrics"], indent=2))

    print("\nGroundedness results saved to:", output_path)