"""LoRA and training-loop tests on a tiny random Llama (no weights needed).

The tokenizer is SmolLM2's (2 MB); CI fetches just the tokenizer files.
"""

import copy
import json
import os

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from tunewise import lora, prompts, synth, train  # noqa: E402

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"


@pytest.fixture(scope="module")
def tok():
    try:
        return transformers.AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    except OSError:
        pytest.skip("SmolLM2 tokenizer not in the local Hugging Face cache")


def tiny(vocab: int, dtype=torch.float32, seed: int = 0, init_range: float = 0.02):
    torch.manual_seed(seed)
    cfg = transformers.LlamaConfig(vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
                                   tie_word_embeddings=True, initializer_range=init_range)
    m = transformers.LlamaForCausalLM(cfg).to(dtype)
    m.eval()
    return m


def test_lora_linear_starts_as_identity_and_merges():
    torch.manual_seed(0)
    base = torch.nn.Linear(16, 8)
    layer = lora.LoRALinear(copy.deepcopy(base), r=4, alpha=8)
    x = torch.randn(3, 16)
    assert torch.equal(layer(x), base(x))  # B = 0
    with torch.no_grad():
        layer.lora_B.normal_()
    assert not torch.allclose(layer(x), base(x))
    torch.testing.assert_close(layer.merged()(x), layer(x), rtol=1e-5, atol=1e-5)
    assert not base.weight.requires_grad or True
    assert not layer.base.weight.requires_grad and layer.lora_A.requires_grad


def test_apply_lora_on_model():
    m = tiny(500)
    ids = torch.randint(0, 500, (2, 9))
    before = m(ids).logits
    n = lora.apply_lora(m, r=4, alpha=8, dropout=0.0)
    assert n == 2 * 7
    torch.testing.assert_close(m(ids).logits, before, rtol=0, atol=0)
    trainable, total = lora.count_params(m)
    names = [k for k, p in m.named_parameters() if p.requires_grad]
    assert names and all(".lora_" in k for k in names)
    assert trainable == sum(p.numel() for k, p in m.named_parameters() if ".lora_" in k)
    for mod in m.modules():
        if isinstance(mod, lora.LoRALinear):
            with torch.no_grad():
                mod.lora_B.normal_(std=0.1)
    adapted = m(ids).logits
    state = lora.lora_state_dict(m)
    lora.merge_lora(m)
    assert not any(isinstance(x, lora.LoRALinear) for x in m.modules())
    torch.testing.assert_close(m(ids).logits, adapted, rtol=1e-4, atol=1e-5)
    # the adapter reloads into a fresh copy and gives the same model
    m2 = tiny(500)
    lora.apply_lora(m2, r=4, alpha=8, dropout=0.0)
    lora.load_lora(m2, state)
    torch.testing.assert_close(m2(ids).logits, adapted, rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError):
        lora.load_lora(tiny(500), state)


def test_lora_gradients_match_finite_differences():
    # float64 throughout (Hugging Face's RMSNorm computes in float32, which would add noise)
    torch.manual_seed(1)
    l1 = lora.LoRALinear(torch.nn.Linear(6, 5).double(), r=2, alpha=4)
    l2 = lora.LoRALinear(torch.nn.Linear(5, 3).double(), r=3, alpha=3)
    for layer in (l1, l2):
        with torch.no_grad():
            layer.lora_B.normal_(std=0.3)
    x = torch.randn(4, 6, dtype=torch.float64)

    def f(a1, b1, a2, b2):
        h = x @ l1.base.weight.T + l1.base.bias + (x @ a1.T @ b1.T) * l1.scale
        h = torch.tanh(h)
        return h @ l2.base.weight.T + l2.base.bias + (h @ a2.T @ b2.T) * l2.scale

    # the module computes the same function...
    torch.testing.assert_close(l2(torch.tanh(l1(x))), f(l1.lora_A, l1.lora_B, l2.lora_A, l2.lora_B))
    # ...and its gradients agree with finite differences
    params = tuple(p.detach().clone().requires_grad_(True) for p in (l1.lora_A, l1.lora_B, l2.lora_A, l2.lora_B))
    assert torch.autograd.gradcheck(f, params)
    # and backprop through the modules gives the same gradients as through f
    l2(torch.tanh(l1(x))).sum().backward()
    f(*params).sum().backward()
    for mod_p, p in zip((l1.lora_A, l1.lora_B, l2.lora_A, l2.lora_B), params):
        torch.testing.assert_close(mod_p.grad, p.grad)
    assert l1.base.weight.grad is None


def test_encode_masks_prompt(tok):
    d = synth.make_doc("receipt", 1, 3)
    e = train.encode(tok, d)
    assert len(e["input_ids"]) == len(e["labels"])
    supervised = [t for t in e["labels"] if t != train.IGNORE]
    assert tok.decode(supervised) == prompts.answer(d["label"]) + "<|im_end|>"
    first = e["labels"].index(supervised[0])
    assert all(t == train.IGNORE for t in e["labels"][:first])
    # the masked part is exactly what the model sees at inference time
    prompt = tok.apply_chat_template(prompts.messages(d), add_generation_prompt=True, return_dict=True)["input_ids"]
    assert e["input_ids"][:first] == prompt


def test_batches_cover_each_example_once_and_are_repeatable(tok):
    ex = [{"input_ids": [0] * (i % 17 + 1), "labels": [0]} for i in range(103)]
    cfg = train.Config(batch_size=8)
    b = train.batches_for_epoch(ex, cfg, 0)
    assert sorted(i for batch in b for i in batch) == list(range(103))
    assert b == train.batches_for_epoch(ex, cfg, 0) and b != train.batches_for_epoch(ex, cfg, 1)


def test_micro_batching_gives_the_same_loss_and_grads(tok):
    docs = synth.make_split("train", 6)
    ex = [train.encode(tok, d) for d in docs]
    m = tiny(len(tok))
    lora.apply_lora(m, r=4, alpha=8, dropout=0.0)
    for mod in m.modules():
        if isinstance(mod, lora.LoRALinear):
            with torch.no_grad():
                mod.lora_B.normal_(std=0.05)
    grads = []
    losses = []
    for micro in (6, 2, 1):
        m.zero_grad()
        loss, n = train.batch_loss(m, ex, micro, tok.eos_token_id, backward=True)
        losses.append(loss)
        grads.append(torch.cat([p.grad.flatten() for p in m.parameters() if p.requires_grad]))
    assert losses[0] == pytest.approx(losses[1], rel=1e-5) == pytest.approx(losses[2], rel=1e-5)
    torch.testing.assert_close(grads[0], grads[1], rtol=1e-4, atol=1e-7)
    torch.testing.assert_close(grads[0], grads[2], rtol=1e-4, atol=1e-7)


def test_lr_schedule():
    cfg = train.Config(lr=1e-3, warmup=0.1)
    lrs = [train.lr_at(s, 100, cfg) for s in range(100)]
    assert lrs[0] == pytest.approx(1e-4) and lrs[9] == pytest.approx(1e-3)
    assert all(a >= b for a, b in zip(lrs[9:], lrs[10:]))
    assert lrs[-1] == pytest.approx(1e-4, rel=0.05)


def _cfg(tmp_path, **kw):
    base = dict(out=str(tmp_path / "run"), epochs=1.0, batch_size=4, micro_batch=2, lr=5e-3, warmup=0.0,
                rank=4, alpha=8, dropout=0.0, eval_every=2, save_every=100, seed=3)
    base.update(kw)
    return train.Config(**base)


# init_range: with the default 0.02 every logit of a random tiny model is ~0 whatever the
# hidden state, so adapters inside the layers can't move the output; 0.5 makes it responsive
@pytest.mark.parametrize("method,lr,ratio", [("lora", 1e-2, 0.7), ("full", 1e-2, 0.6)])
def test_training_reduces_loss(tok, tmp_path, method, lr, ratio):
    docs = synth.make_split("train", 4)
    cfg = _cfg(tmp_path, epochs=30.0, eval_every=10, method=method, lr=lr)
    state = train.train(cfg, lm=tiny(len(tok), init_range=0.5), tok=tok, train_docs=docs, val_docs=docs,
                        log=lambda s: None)
    rows = [json.loads(x) for x in open(os.path.join(cfg.out, "log.jsonl"))]
    vals = [r["val_loss"] for r in rows if "val_loss" in r]
    assert state["step"] == 30 and vals[-1] < vals[0] * ratio, vals
    for f in ("final.pt", "best.pt", "last.pt", "config.json"):
        assert os.path.exists(os.path.join(cfg.out, f))


@pytest.mark.parametrize("method", ["lora", "full"])
def test_resume_is_exact(tok, tmp_path, method):
    docs = synth.make_split("train", 16)
    val = synth.make_split("val", 4)
    kw = dict(method=method, dropout=0.1 if method == "lora" else 0.0, lr=1e-3)
    straight = _cfg(tmp_path / "a", **kw)
    train.train(straight, lm=tiny(len(tok)), tok=tok, train_docs=docs, val_docs=val, log=lambda s: None)
    split = _cfg(tmp_path / "b", **kw)
    train.train(split, lm=tiny(len(tok)), tok=tok, train_docs=docs, val_docs=val, log=lambda s: None, stop_at=2)
    train.train(split, lm=tiny(len(tok)), tok=tok, train_docs=docs, val_docs=val, log=lambda s: None)
    a = [json.loads(x) for x in open(os.path.join(straight.out, "log.jsonl"))]
    b = [json.loads(x) for x in open(os.path.join(split.out, "log.jsonl"))]
    assert [r["loss"] for r in a if "loss" in r] == pytest.approx([r["loss"] for r in b if "loss" in r], rel=1e-6)
    wa = torch.load(os.path.join(straight.out, "final.pt"), weights_only=False)["weights"]
    wb = torch.load(os.path.join(split.out, "final.pt"), weights_only=False)["weights"]
    for k in wa:
        torch.testing.assert_close(wa[k], wb[k], rtol=1e-6, atol=1e-7)


def test_checkpoint_merges_into_a_plain_model(tok, tmp_path, monkeypatch):
    """best.pt -> load_adapter (base + adapter, merged) gives the adapted model's logits,
    and save_pretrained/from_pretrained keeps them (what `tunewise export` does)."""
    docs = synth.make_split("train", 4)
    base_dir = tmp_path / "base"
    tiny(len(tok), init_range=0.5).save_pretrained(base_dir)
    cfg = _cfg(tmp_path, epochs=3.0, model=str(base_dir), lr=1e-2)
    adapted = transformers.LlamaForCausalLM.from_pretrained(base_dir)
    train.train(cfg, lm=adapted, tok=tok, train_docs=docs, val_docs=docs, log=lambda s: None)
    adapted.eval()
    ids = torch.tensor([train.encode(tok, docs[0])["input_ids"]])
    with torch.no_grad():
        want = adapted(ids).logits
        merged = train.load_adapter(os.path.join(cfg.out, "final.pt"))
        torch.testing.assert_close(merged(ids).logits, want, rtol=1e-3, atol=1e-3)
        assert not torch.allclose(transformers.LlamaForCausalLM.from_pretrained(base_dir)(ids).logits, want, atol=1e-3)
        merged.save_pretrained(tmp_path / "export")
        again = transformers.LlamaForCausalLM.from_pretrained(tmp_path / "export").eval()
        torch.testing.assert_close(again(ids).logits, want, rtol=1e-3, atol=1e-3)
