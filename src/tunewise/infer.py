"""Running a Hugging Face causal LM on the prompts (PyTorch, CPU)."""

from __future__ import annotations

import time

BASE_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"


def load(model: str = BASE_MODEL):
    """(model, tokenizer) from a training checkpoint (.pt), a local directory or the local
    Hugging Face cache. A LoRA checkpoint is merged into its base model."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if model.endswith(".pt"):
        from .train import load_adapter
        lm = load_adapter(model)
        tok = AutoTokenizer.from_pretrained(lm.name_or_path, local_files_only=True)
        return lm, tok
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    lm = AutoModelForCausalLM.from_pretrained(model, local_files_only=True, dtype=torch.float32)
    lm.eval()
    return lm, tok


def _json_stopper(tok, prompt_len: int):
    """Stops each sequence once its output holds a complete JSON object.

    The scorer only reads the first object, so tokens after it can't change the score;
    stopping there saves time for models that keep talking.
    """
    import torch
    from transformers import StoppingCriteria

    from .score import parse_json

    class Stop(StoppingCriteria):
        def __call__(self, input_ids, scores, **kw):
            done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
            for i in range(input_ids.shape[0]):
                if "}" in tok.decode(input_ids[i, -1:]):
                    text = tok.decode(input_ids[i, prompt_len:], skip_special_tokens=True)
                    done[i] = parse_json(text) is not None
            return done

    return Stop()


def generate_batch(lm, tok, chats: list[list[dict]], max_new_tokens: int = 320) -> list[dict]:
    """Greedy decoding of several chats at once (left-padded). Seconds are the batch time
    divided evenly over its chats."""
    import torch
    from transformers import StoppingCriteriaList

    tok.padding_side = "left"
    texts = [tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False) for m in chats]
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
    plen = enc["input_ids"].shape[1]
    stop = StoppingCriteriaList([_json_stopper(tok, plen)])
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = lm.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                          pad_token_id=tok.eos_token_id, stopping_criteria=stop)
    seconds = (time.perf_counter() - t0) / len(chats)
    rows = []
    for i in range(len(chats)):
        new = out[i, plen:].tolist()
        n = new.index(tok.eos_token_id) if tok.eos_token_id in new else len(new)
        rows.append({"output": tok.decode(new[:n], skip_special_tokens=True),
                     "prompt_tokens": int(enc["attention_mask"][i].sum()), "gen_tokens": n,
                     "seconds": round(seconds, 3)})
    return rows


def generate(lm, tok, msgs: list[dict], max_new_tokens: int = 320) -> dict:
    """Greedy decoding of one chat. Returns text, token counts and seconds."""
    return generate_batch(lm, tok, [msgs], max_new_tokens)[0]
