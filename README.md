# tunewise

[![CI](https://github.com/Sabir-developer-hub/tunewise/actions/workflows/ci.yml/badge.svg)](https://github.com/Sabir-developer-hub/tunewise/actions/workflows/ci.yml)

Fine-tuning a 135M-parameter language model to turn business documents into JSON, on a laptop CPU, with my own LoRA and training loop (no `peft`, no `trl`, no trainer class). The model is [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), the same one my C++ inference engine [tokenwise](https://github.com/Sabir-developer-hub/tokenwise) runs.

**Status:** milestone 2 of 6 (own LoRA and training loop, first fine-tune). See the [roadmap](#roadmap).

## The task

Four kinds of documents: invoices (with line items), receipts, purchase orders and shipping notices. The prompt names the fields; the model must answer with one JSON object:

```
Extract these fields from the shipping notice below as JSON: tracking_number, carrier, ship_date,
origin (city), destination (city), packages, weight_kg.
Use null for a field that is not in the document, YYYY-MM-DD for dates and plain numbers for amounts.

Subject: Your shipment is on its way (1Z2017039211280843)

Good news: 1 package left Gdansk on Jan 02 2026 with Bluewave Cargo, headed for Lisbon.
Total weight is 769.3kg. Track it with number 1Z2017039211280843.
Order ref NN-83079
```

```json
{"tracking_number": "1Z2017039211280843", "carrier": "Bluewave Cargo", "ship_date": "2026-01-02",
 "origin": "Gdansk", "destination": "Lisbon", "packages": 1, "weight_kg": 769.3}
```

## The data

`src/tunewise/synth.py` generates the documents. It draws the record first and then writes it out, so every label is exact and no model is needed to make labels. All of it is synthetic: no real companies, people or documents.

What the model has to see through:

- **Five layouts per type:** a labelled form, an email, a `KEY=value` printout, a two-column page flattened by PDF-to-text, and a paragraph of prose.
- **Formats:** six date formats normalized to ISO, amounts like `$1,234.50`, `1234.50 USD` and European `1.234,50`, and 12-hour times that must become 24-hour.
- **Distractors:** reference numbers, phone numbers, unit prices, subtotals, item prices on receipts, cash tendered and change.
- **Absent fields**, which must come back as `null`: no due date, no tax, no card for cash payments, no delivery date.

**Splits** use disjoint seeds, so no document appears in two of them. Layouts 0-3 are used for train, val and test. Layout 4, the prose paragraph, is **never trained on**: the `heldout` split measures whether the model learned the task or memorized the templates.

## Scoring

`src/tunewise/score.py` scores every expected field, including the ones whose answer is `null`:

| outcome | meaning |
|---|---|
| correct | the value matches (numbers to the cent, dates exactly, strings ignoring case and spacing) |
| wrong | a value was given but it is not the expected one |
| missed | a value was expected, but the output has none |
| invented | `null` was expected, but the output has a value |

Invoice line items are scored per item and per item field, matched by position. A missing item costs all of its fields, and an extra item counts as invented. The JSON parser tolerates code fences and chatter around the object, so models aren't penalized for formatting habits, only for wrong data.

## Baseline: the base model, prompted

SmolLM2-135M-Instruct as downloaded, greedy decoding, 100 documents per split (`evals/runs/base-*`):

| prompt | split | docs | fields correct | documents fully correct | valid JSON |
|---|---|---|---|---|---|
| 0-shot | test | 100 | 7.4% | 0% | 33% |
| 0-shot | held-out layout | 100 | 8.4% | 0% | 24% |
| 1-shot | test | 100 | 26.9% | 4% | 67% |
| 1-shot | held-out layout | 36 | 40.1% | 5.6% | 78% |

The 1-shot held-out run stopped at 36 documents (9 per type): another process took most of the CPU that night, and generation fell to about 4 tokens per second. With so few documents, its higher score than on the test split is within noise.

The base model mostly writes its own JSON: renamed keys (`shipping_date`, `destinations`), dates copied as printed, and lists that repeat until the token limit. One example in the prompt (1-shot) fixes the key names. Fine-tuning comes next.

## Fine-tuning: my own LoRA and training loop

No `peft`, no `trl`, no trainer class. Two files, both short enough to read in one sitting:

**`src/tunewise/lora.py`** wraps a `nn.Linear` as `y = Wx + (alpha/r) * B(A(dropout(x)))`. `W` is frozen, `A` starts random (Kaiming) and `B` starts at zero, so the wrapped model is exactly the base model at step 0. After training, `merge_lora` folds `(alpha/r) * B @ A` into `W` and leaves a plain `nn.Linear`, so the fine-tuned model has the same shape and speed as the base one. With rank 16 on all seven projections of every layer (`q k v o gate up down`), 4,884,480 of 139,399,488 parameters train (3.5%).

**`src/tunewise/train.py`** is the supervised fine-tuning loop:

- **Loss on the answer only.** The prompt (system message, field list, document) is masked with `-100`, so the model learns to write the JSON, not to reproduce documents.
- **Length-bucketed batches**, reshuffled each epoch with a seed derived from the epoch, so padding stays small and a resumed run sees the same order.
- **Gradient accumulation:** an 8-sequence batch runs as micro-batches of 4. The loss is a token mean over the whole batch, not a mean of micro-batch means, so accumulation gives the same gradient as one big batch (tested).
- **AdamW, gradient clipping at 1.0, linear warmup** (5% of steps) then **cosine decay** to 10% of the peak learning rate.
- **Validation** every N steps. Checkpoints `best.pt`, `last.pt`, `final.pt` are written atomically (temp file, then rename).
- **Exact resume:** a checkpoint holds the weights, optimizer state, step, and Python and torch RNG states, and a resumed run matches the uninterrupted one to within 1e-6 in losses and weights (tested for LoRA and full fine-tuning). The real run needed it: the process died at step 99 of 100, and the restart from the step-90 checkpoint reproduced the first attempt's losses for steps 91-99 exactly.

`tests/test_train.py` checks the parts against their definitions on tiny random models: a LoRA layer starts as the identity and merges exactly; its gradients match finite differences (`torch.autograd.gradcheck` in float64); masking covers exactly the prompt; batches cover every example once; micro-batching gives the same loss and gradients; the schedule has the right shape; training lowers the loss; resume is exact; a saved checkpoint loads and merges into a plain model with the same outputs.

### The run

| setting | value |
|---|---|
| training documents | 800 (200 per type, layouts 0-3) |
| validation documents | 40 |
| epochs | 1 (100 optimizer steps of 8 sequences) |
| LoRA | rank 16, alpha 32, dropout 0.05, all 7 projections |
| learning rate | 3e-4 peak, 5 warmup steps, cosine to 3e-5 |
| hardware | laptop CPU (i7-1165G7), about 95 seconds per step, 3.3 hours in all |
| tokens seen | 250,398 |

![training and validation loss](docs/loss.png)

Validation loss on the answer tokens fell from 0.349 at step 0 to 0.030 at step 100, most of it in the first 30 steps. The run is small on purpose: the CPU was shared with another process that took most of its cores that night, so one epoch over 800 documents was what fit. The learning curve in the ablations shows how much the later steps were worth.

## Build and run

```
python -m venv .venv
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\pip install -e ".[train,dev]"
pytest -q

tunewise show --split test --index 3            # one prompt and its answer
tunewise data --split train --n 2000 --out data/train.jsonl
tunewise predict --split test --n 100 --shots 1 --out evals/runs/base-1shot/test.jsonl
tunewise score --write evals/runs/base-1shot/test.jsonl

tunewise train --out checkpoints/lora-r16 --n-train 800 --n-val 40 --epochs 1 --lr 3e-4 --eval-every 10
python scripts/plot_curves.py checkpoints/lora-r16 --out docs/loss.png
```

The model is loaded from the local Hugging Face cache (`local_files_only`). Download it once with `huggingface-cli download HuggingFaceTB/SmolLM2-135M-Instruct`.

## Roadmap

- [x] **M1 data and baseline:** document generator, field scorer, base-model baseline
- [x] **M2 LoRA and training loop:** own LoRA layers, loss on answer tokens only, gradient accumulation, schedule, exact resume
- [ ] **M3 evals:** base vs fine-tuned vs Gemini, per field, type and layout, held-out layouts, latency and cost
- [ ] **M4 into tokenwise:** merge the adapter, export to tokenwise, check logits, quantize, serve through routewise
- [ ] **M5 ablations:** LoRA rank, data size, epochs, LoRA vs full fine-tuning
- [ ] **M6 write-up**
