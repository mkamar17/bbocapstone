import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model(model_name="Qwen/Qwen2.5-3B-Instruct"):

    device = "mps" if torch.backends.mps.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float16 if device == "mps" else torch.float32,
        low_cpu_mem_usage=True
    ).to(device)

    model.eval()

    print(f"Model: {model_name}")
    print(f"Device: {device}")

    return model, tokenizer