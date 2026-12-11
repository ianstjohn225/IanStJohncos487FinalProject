import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

if __name__ == "__main__":
    model_name = "Qwen/Qwen2.5-3B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16
    )
    model.generation_config.do_sample = False
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None

    model = model.to("cuda")
    model.eval()

    claim = (
        "Treatment X reduces mortality in all patient populations."
    )

    evidence = (
        "[Source 1] A randomized controlled trial involving "
        "500 hospitalized patients found mortality rates of "
        "10% in the treatment group and 20% in the control group."
    )

    system_prompt = (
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

    messages = [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": (
                f"Claim:\n{claim}\n\n"
                f"Evidence:\n{evidence}\n\n"
                "Provide a verdict, explanation, and limitations."
            )
        }
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to("cuda")

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False
        )

        input_length = inputs["input_ids"].shape[1]
        generated_tokens = outputs[0][input_length:]
        answer = tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True
        )

        print(answer)