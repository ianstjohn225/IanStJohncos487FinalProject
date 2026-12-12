import argparse
import json
import torch
from pathlib import Path
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

SYSTEM_PROMPT = (
    "You are a scientific evidence assessment assistant.\n"
    "Assess the claim using only the supplied evidence.\n\n"

    "Choose exactly one verdict:\n"
    "SUPPORTED: The evidence directly supports the claim.\n"
    "REFUTED: The evidence directly contradicts the claim.\n"
    "INSUFFICIENT EVIDENCE: The evidence neither supports "
    "nor contradicts the claim.\n\n"

    "Rules:\n"
    "- Evaluate the claim as written.\n"
    "- Do not introduce assumptions or additional facts.\n"
    "- Do not reverse numerical values or study groups.\n"
    "- Missing study details do not automatically invalidate "
    "a supported claim.\n"
    "- Cite evidence using its exact source identifier.\n\n"

    "Use the following response format:\n"
    "Verdict: <verdict>\n"
    "Explanation: <explanation with citations>\n"
    "Limitations: <limitations of the supplied evidence>\n\n"

    "Keep the response under 150 words."
)

def load_evidence(evidence_path):
    with open(evidence_path, "r", encoding="utf-8") as file:
        records = json.load(file)
        if not isinstance(records, list):
            raise ValueError("Evidence file must contain a list of query records")
        if not records:
            raise ValueError("Evidence file contains no query records")
        return records

def load_generator(model_name="Qwen/Qwen2.5-3B-Instruct", device="cuda"):
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but is not available")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if device.startswith("cuda"):
        dtype = (
            torch.bfloat16
            if torch.cuda.is_bf16_supported()
            else torch.float16
        )
    else:
        dtype = torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype
    )
    model = model.to(device)
    model.eval()

    model.generation_config.do_sample = False
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None

    return model, tokenizer

def build_prompt(query, evidence, tokenizer, system_prompt=SYSTEM_PROMPT):
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must contain nonempty text")
    evidence_blocks = []
    for entry in evidence:
        source_id = entry["source_id"]
        text = entry["text"]
        block = f"[{source_id}]\n{text}"
        evidence_blocks.append(block)
    assert len(evidence_blocks) == len(evidence), (
        f"Expected {len(evidence)} evidence blocks, "
        f"but constructed {len(evidence_blocks)}."
    )
    evidence_text = "\n\n".join(evidence_blocks)
    if not evidence_text:
        evidence_text = "No scientific evidence was provided."
    messages = [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": (
                f"Claim:\n{query}\n\n"
                f"Scientific evidence:\n{evidence_text}\n\n"
                "Provide a verdict, explanation, and limitations."
            )
        }
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    return prompt
    

def generate_answer(query, evidence, model, tokenizer, max_new_tokens=512, system_prompt=SYSTEM_PROMPT):
    if max_new_tokens <= 0:
        raise ValueError("Maximum number of generated tokens must be positive")
    prompt = build_prompt(
        query,
        evidence,
        tokenizer,
        system_prompt=system_prompt
    )
    device = next(model.parameters()).device
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False
    ).to(device)
    input_length = inputs["input_ids"].shape[1]
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False
        )
    generated_tokens = outputs[0][input_length:]
    if len(generated_tokens) >= max_new_tokens:
        print("Warning: Answer may have been truncated")
    answer = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )
    answer = answer.strip()
    return answer

def generate_answers(records, model, tokenizer, max_new_tokens=512, system_prompt=SYSTEM_PROMPT):
    all_answers = []
    for record in tqdm(records, desc="Generating answers"):
        query_id = record["query_id"]
        query = record["query"]
        evidence = record["evidence"]
        answer = generate_answer(
            query,
            evidence,
            model,
            tokenizer,
            max_new_tokens=max_new_tokens,
            system_prompt=system_prompt
        )
        if not answer.strip():
            tqdm.write(
                f"Warning: Query {query_id} produced an empty answer."
            )
        result = {
            "query_id": query_id,
            "query": query,
            "evidence": evidence,
            "answer": answer
        }
        all_answers.append(result)
    return all_answers

def save_answers(all_answers, output_path):
    Path(output_path).parent.mkdir(
        parents=True,
        exist_ok=True
    )
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            all_answers,
            file,
            indent=2,
            ensure_ascii=False
        )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate evidence-grounded scientific answers")

    parser.add_argument("--evidence_path", default="Evidence Results/en_dev_evidence.json", help="Path to the retrieved evidence JSON file")
    parser.add_argument("--max_new_tokens", type=int, default=512, help="Maximum number of tokens generated per answer")
    parser.add_argument("--model_name", default="Qwen/Qwen2.5-3B-Instruct", help="Name of the LLM model")
    parser.add_argument("--device", default="cuda", help="Device")
    parser.add_argument("--sample_size", type=int, default=None, help="Optional sample size for tests")
    parser.add_argument("--output_path", default="Generation Results/en_dev_answers.json", help="Path to the saved output")
    args = parser.parse_args()

    if args.max_new_tokens <= 0:
        parser.error("Maximum generated tokens must be positive")

    records = load_evidence(args.evidence_path)

    print("Queries loaded:", len(records))
    if args.sample_size is not None:
        if args.sample_size <= 0:
            parser.error("Sample size must be positive")

        records = records[:args.sample_size]

    print("Queries to process:", len(records))
    model, tokenizer = load_generator(
        model_name=args.model_name,
        device=args.device
    )

    all_answers = generate_answers(
        records,
        model,
        tokenizer,
        max_new_tokens=args.max_new_tokens
    )

    evidence_name = Path(args.evidence_path).stem
    model_name = args.model_name.split("/")[-1]
    if args.sample_size is not None:
        evidence_name += f"_sample{args.sample_size}"

    output_path = args.output_path

    if output_path is None:
        output_path = (
            f"Generation Results/"
            f"{evidence_name}"
            f"_{model_name}"
            f"_mt{args.max_new_tokens}.json"
        )

    save_answers(all_answers, output_path)

    print("\nGeneration statistics:")
    print("Model:", args.model_name)
    print("Queries processed:", len(all_answers))

    empty_answers = sum(
        not record["answer"].strip()
        for record in all_answers
    )

    print("Empty answers:", empty_answers)
    print("Nonempty answers:", len(all_answers) - empty_answers)
    print("Maximum generated tokens:", args.max_new_tokens)
    print("Answers saved to:", output_path)