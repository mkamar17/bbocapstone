import torch


def generate_response(
    model,
    tokenizer,
    prompt,
    system_prompt="You are a helpful assistant.",
    temperature=0.7,
    top_k=20,
    top_p=0.9,
    max_new_tokens=512
):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt}
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=False
    ).to(model.device)

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            do_sample=True,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            max_new_tokens=max_new_tokens
        )

    input_length = inputs.input_ids.shape[1]
    generated_tokens = outputs[0][input_length:]

    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )

    return {
        "response": response,
        "input_tokens": input_length,
        "output_tokens": len(generated_tokens),
        "token_limit_reached": len(generated_tokens) >= max_new_tokens,
        "temperature": temperature,
        "top_k": top_k,
        "top_p": top_p,
        "max_new_tokens": max_new_tokens
    }


def analyse_tokens(tokenizer, text):
    tokens = tokenizer.tokenize(text)

    return {
        "text": text,
        "tokens": tokens,
        "token_count": len(tokens)
    }