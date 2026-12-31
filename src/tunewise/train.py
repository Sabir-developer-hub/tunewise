"""The training loop: supervised fine-tuning with loss on the answer tokens only.

Written out instead of using a trainer library, so every step is visible:
tokenize -> mask the prompt -> length-bucketed batches -> forward -> token-mean loss ->
gradient accumulation -> clip -> AdamW -> warmup + cosine schedule -> periodic validation
-> checkpoints that resume exactly (model, optimizer, schedule, data order, RNG).
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field

import torch

from . import lora, prompts, synth

IGNORE = -100


@dataclass
class Config:
    out: str = "checkpoints/run"
    model: str = "HuggingFaceTB/SmolLM2-135M-Instruct"
    method: str = "lora"            # lora | full
    n_train: int = 2000
    n_val: int = 100
    epochs: float = 2.0
    batch_size: int = 8             # sequences per optimizer step
    micro_batch: int = 4            # sequences per forward pass
    lr: float = 2e-4
    warmup: float = 0.05            # fraction of steps
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    rank: int = 16
    alpha: float = 32.0
    dropout: float = 0.05
    targets: tuple[str, ...] = lora.DEFAULT_TARGETS
    eval_every: int = 50
    save_every: int = 50
    seed: int = 0
    threads: int = 0                # 0 = torch default
    extra: dict = field(default_factory=dict)


# ---------------------------------------------------------------- data


def encode(tok, doc: dict) -> dict:
    """input_ids and labels for one document; labels are IGNORE on the prompt."""
    msgs = prompts.messages(doc)
    prompt_ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_dict=True)["input_ids"]
    full = msgs + [{"role": "assistant", "content": prompts.answer(doc["label"])}]
    full_ids = tok.apply_chat_template(full, return_dict=True)["input_ids"]
    if full_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError("chat template: the prompt is not a prefix of the full conversation")
    # supervise the answer and the end-of-turn token; drop anything after it (a trailing newline)
    end = tok.convert_tokens_to_ids("<|im_end|>")
    stop = full_ids.index(end, len(prompt_ids)) + 1
    full_ids = full_ids[:stop]
    labels = [IGNORE] * len(prompt_ids) + full_ids[len(prompt_ids):]
    return {"id": doc["id"], "input_ids": full_ids, "labels": labels}


def collate(examples: list[dict], pad_id: int) -> dict[str, torch.Tensor]:
    n = max(len(e["input_ids"]) for e in examples)
    ids = torch.full((len(examples), n), pad_id, dtype=torch.long)
    labels = torch.full((len(examples), n), IGNORE, dtype=torch.long)
    mask = torch.zeros((len(examples), n), dtype=torch.long)
    for i, e in enumerate(examples):
        k = len(e["input_ids"])
        ids[i, :k] = torch.tensor(e["input_ids"])
        labels[i, :k] = torch.tensor(e["labels"])
        mask[i, :k] = 1
    return {"input_ids": ids, "labels": labels, "attention_mask": mask}


def batches_for_epoch(examples: list[dict], cfg: Config, epoch: int) -> list[list[int]]:
    """Optimizer-step batches of example indices. Length-bucketed so padding stays small,
    shuffled with a seed derived from the epoch so a resumed run sees the same order."""
    r = random.Random(f"{cfg.seed}/{epoch}")
    order = list(range(len(examples)))
    r.shuffle(order)
    chunk = cfg.batch_size * 16
    out = []
    for s in range(0, len(order), chunk):
        part = sorted(order[s:s + chunk], key=lambda i: len(examples[i]["input_ids"]))
        out += [part[j:j + cfg.batch_size] for j in range(0, len(part), cfg.batch_size)]
    r.shuffle(out)
    return out


# ---------------------------------------------------------------- loss


def batch_loss(model, examples: list[dict], micro: int, pad_id: int, backward: bool) -> tuple[float, int]:
    """Token-mean cross-entropy over all answer tokens in the batch, split into micro-batches.
    Returns (loss, number of answer tokens). With backward=True gradients accumulate."""
    n_tokens = sum(sum(1 for t in e["labels"][1:] if t != IGNORE) for e in examples)
    total = 0.0
    for s in range(0, len(examples), micro):
        b = collate(examples[s:s + micro], pad_id)
        logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
        # position t predicts token t+1
        loss_sum = torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, logits.shape[-1]).float(), b["labels"][:, 1:].reshape(-1),
            ignore_index=IGNORE, reduction="sum")
        if backward:
            (loss_sum / n_tokens).backward()
        total += loss_sum.item()
    return total / n_tokens, n_tokens


def evaluate(model, examples: list[dict], cfg: Config, pad_id: int) -> float:
    was = model.training
    model.eval()
    with torch.no_grad():
        tot, ntok = 0.0, 0
        for s in range(0, len(examples), cfg.micro_batch * 2):
            loss, n = batch_loss(model, examples[s:s + cfg.micro_batch * 2], cfg.micro_batch * 2, pad_id, False)
            tot += loss * n
            ntok += n
    model.train(was)
    return tot / ntok


# ---------------------------------------------------------------- schedule


def lr_at(step: int, total: int, cfg: Config) -> float:
    warm = max(1, int(total * cfg.warmup))
    if step < warm:
        return cfg.lr * (step + 1) / warm
    progress = (step - warm) / max(1, total - warm)
    return cfg.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress))))


# ---------------------------------------------------------------- model


def prepare_model(cfg: Config, lm=None):
    """Loads the model (unless given) and sets up what trains."""
    if lm is None:
        from transformers import AutoModelForCausalLM
        lm = AutoModelForCausalLM.from_pretrained(cfg.model, local_files_only=True, dtype=torch.float32)
    if cfg.method == "lora":
        lora.apply_lora(lm, cfg.rank, cfg.alpha, cfg.dropout, tuple(cfg.targets))
    elif cfg.method == "full":
        for p in lm.parameters():
            p.requires_grad_(True)
    else:
        raise ValueError(f"unknown method {cfg.method}")
    return lm


def trainable_state(model, cfg: Config) -> dict[str, torch.Tensor]:
    if cfg.method == "lora":
        return lora.lora_state_dict(model)
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def save_checkpoint(path: str, model, opt, cfg: Config, state: dict) -> None:
    tmp = path + ".tmp"
    torch.save({"weights": trainable_state(model, cfg), "optimizer": opt.state_dict(),
                "config": asdict(cfg), "state": state, "torch_rng": torch.get_rng_state(),
                "py_rng": random.getstate()}, tmp)
    os.replace(tmp, path)


def load_adapter(model_dir_or_ckpt: str, base: str | None = None):
    """A ready-to-run model from a checkpoint file: base + adapter, merged."""
    from transformers import AutoModelForCausalLM
    ck = torch.load(model_dir_or_ckpt, map_location="cpu", weights_only=False)
    cfg = Config(**{k: v for k, v in ck["config"].items()})
    lm = AutoModelForCausalLM.from_pretrained(base or cfg.model, local_files_only=True, dtype=torch.float32)
    if cfg.method == "lora":
        lora.apply_lora(lm, cfg.rank, cfg.alpha, 0.0, tuple(cfg.targets))
        lora.load_lora(lm, ck["weights"])
        lora.merge_lora(lm)
    else:
        lm.load_state_dict(ck["weights"])
    lm.eval()
    return lm


# ---------------------------------------------------------------- loop


def train(cfg: Config, lm=None, tok=None, train_docs=None, val_docs=None, log=print,
          stop_at: int | None = None) -> dict:
    """Trains until the schedule ends (or until step stop_at, to test resuming)."""
    if cfg.threads:
        torch.set_num_threads(cfg.threads)
    if tok is None:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(cfg.model, local_files_only=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    train_docs = train_docs if train_docs is not None else synth.make_split("train", cfg.n_train)
    val_docs = val_docs if val_docs is not None else synth.make_split("val", cfg.n_val)
    train_ex = [encode(tok, d) for d in train_docs]
    val_ex = [encode(tok, d) for d in val_docs]

    os.makedirs(cfg.out, exist_ok=True)
    ckpt = os.path.join(cfg.out, "last.pt")
    resume = torch.load(ckpt, map_location="cpu", weights_only=False) if os.path.exists(ckpt) else None

    torch.manual_seed(cfg.seed)
    model = prepare_model(cfg, lm)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = math.ceil(len(train_ex) / cfg.batch_size)
    total = max(1, int(round(steps_per_epoch * cfg.epochs)))
    state = {"step": 0, "best_val": float("inf"), "best_step": -1, "seconds": 0.0, "tokens": 0}

    if resume:
        if resume["config"]["method"] != cfg.method:
            raise ValueError("checkpoint was trained with a different method")
        if cfg.method == "lora":
            lora.load_lora(model, resume["weights"])
        else:
            model.load_state_dict(resume["weights"])
        opt.load_state_dict(resume["optimizer"])
        state = resume["state"]
        torch.set_rng_state(resume["torch_rng"])
        random.setstate(resume["py_rng"])
        log(f"resumed at step {state['step']}")
    else:
        with open(os.path.join(cfg.out, "config.json"), "w", encoding="utf-8") as f:
            json.dump(asdict(cfg), f, indent=2)
        trainable, n_all = lora.count_params(model)
        log(f"{len(train_ex)} train / {len(val_ex)} val examples, {total} steps, "
            f"{trainable:,} of {n_all:,} parameters train ({trainable / n_all:.2%})")
        if total and state["step"] == 0:
            v = evaluate(model, val_ex, cfg, pad_id)
            _log_row(cfg, {"step": 0, "val_loss": v})
            log(f"step 0 val loss {v:.4f}")

    model.train()
    while state["step"] < total:
        step = state["step"]
        epoch, in_epoch = divmod(step, steps_per_epoch)
        batch = batches_for_epoch(train_ex, cfg, epoch)[in_epoch]
        lr = lr_at(step, total, cfg)
        for g in opt.param_groups:
            g["lr"] = lr
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss, ntok = batch_loss(model, [train_ex[i] for i in batch], cfg.micro_batch, pad_id, True)
        gnorm = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip).item()
        opt.step()
        dt = time.perf_counter() - t0
        state["step"] = step + 1
        state["seconds"] += dt
        state["tokens"] += sum(len(train_ex[i]["input_ids"]) for i in batch)
        row = {"step": state["step"], "loss": loss, "lr": lr, "grad_norm": gnorm, "seconds": dt}
        done = state["step"] == total
        if state["step"] % cfg.eval_every == 0 or done:
            row["val_loss"] = evaluate(model, val_ex, cfg, pad_id)
            if row["val_loss"] < state["best_val"]:
                state["best_val"], state["best_step"] = row["val_loss"], state["step"]
                torch.save({"weights": trainable_state(model, cfg), "config": asdict(cfg), "state": dict(state)},
                           os.path.join(cfg.out, "best.pt"))
        _log_row(cfg, row)
        log(f"step {state['step']}/{total} loss {loss:.4f} lr {lr:.2e} gnorm {gnorm:.2f} {dt:.1f}s"
            + (f" | val {row['val_loss']:.4f}" if "val_loss" in row else ""))
        if state["step"] % cfg.save_every == 0 or done or state["step"] == stop_at:
            save_checkpoint(ckpt, model, opt, cfg, state)
        if state["step"] == stop_at:
            return state
    torch.save({"weights": trainable_state(model, cfg), "config": asdict(cfg), "state": dict(state)},
               os.path.join(cfg.out, "final.pt"))
    return state


def _log_row(cfg: Config, row: dict) -> None:
    with open(os.path.join(cfg.out, "log.jsonl"), "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row) + "\n")
