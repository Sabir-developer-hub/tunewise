# tunewise

[![CI](https://github.com/Sabir-developer-hub/tunewise/actions/workflows/ci.yml/badge.svg)](https://github.com/Sabir-developer-hub/tunewise/actions/workflows/ci.yml)

Fine-tuning a 135M-parameter language model to turn business documents into JSON, on a laptop CPU, with my own LoRA and training loop (no `peft`, no `trl`, no trainer class). The model is [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), the same one my C++ inference engine [tokenwise](https://github.com/Sabir-developer-hub/tokenwise) runs.

**Status:** milestone 3 of 6 (fine-tuned model evaluated against the base model and Gemini). See the [roadmap](#roadmap).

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

## Results: base vs fine-tuned vs Gemini

100 test documents (layouts 0-3) and 100 documents in the held-out prose layout, greedy decoding. The fine-tuned model gets the plain 0-shot prompt; it is served by [tokenwise](https://github.com/Sabir-developer-hub/tokenwise) (see below). Gemini is `gemini-3.1-flash-lite` with the same 0-shot prompt at temperature 0.

| model | split | fields correct | documents fully correct | valid JSON | cost per 1,000 docs |
|---|---|---|---|---|---|
| base, 0-shot | test | 7.4% | 0% | 33% | local |
| base, 1-shot | test | 26.9% | 4% | 67% | local |
| **fine-tuned, 0-shot** | test | **87.1%** | **56%** | 97% | local |
| Gemini 3.1 Flash-Lite | test | 99.2% | 93% | 100% | $0.23 |
| base, 0-shot | held-out layout | 8.4% | 0% | 24% | local |
| **fine-tuned, 0-shot** | held-out layout | **85.1%** | **51%** | 99% | local |
| Gemini 3.1 Flash-Lite | held-out layout | 98.9% | 90% | 100% | $0.23 |

Full breakdowns per type, layout and field: [`evals/compare-test.md`](evals/compare-test.md), [`evals/compare-heldout.md`](evals/compare-heldout.md) (made by `scripts/compare.py`, which scores every run on the same documents).

What the numbers say:

- **100 steps of LoRA took the 135M model from 7% to 87% of fields**, and from 33% to 97% valid JSON, with no example in the prompt. It now uses the right keys, normalizes dates and amounts, and writes `null` for absent fields (8 invented values in 924 fields).
- **It learned the task, not the templates.** On the prose layout it never saw in training it scores 85.1%, two points below the trained layouts. Shipping notices are near perfect there (99.4%).
- **Where it still fails:**
  - **Invoices** score 80% on test and 75% on held-out. Line items are the weakest part: each item needs three values in the right order, and two invoices looped until the 320-token limit, which is also where 2 of the 3 invalid JSON outputs come from.
  - **Receipt times (52%)** are the most telling error: **all 11 PM times are wrong, while 13 of 14 AM or 24-hour times are right.** The model copies the minutes and guesses the hour (`8:05 PM` comes out as `08:05`, `2:40 PM` as `20:40`). Adding 12 to the hour is arithmetic, which a 135M model does not learn from 200 receipts in one epoch.
  - **Layout 3**, a two-column page flattened by PDF-to-text, is the hardest of the trained layouts (76.7%), because labels and values sit far apart.
- **Gemini is still clearly better**, at about $0.0002 per document. The fine-tune's case is cost, privacy and latency. It runs on a laptop, sends nothing out, and needs no API key. That matters when the documents are private, and Gemini's free tier may use prompts for training.

**Two label defects the evaluation found.** Gemini's "errors" on purchase orders led me to two problems in my own generator, not in Gemini:

- **No currency in the document.** In 15% of cases `fmt_amount` prints a bare number. When that amount is the only place the currency could appear, the label still names a currency the document doesn't show: 3 of 50 test documents with a currency field, and 2 of 50 held-out.
- **`Rs` is ambiguous.** It is the only marker for PKR, so a model that answers `INR` is not unreasonable. A third judgement call: the email layout writes `From: Blue Labs purchasing`, and the label says `Blue Labs`.

Together these cost Gemini 6 of its 7 test "errors" and change every score by under 0.4 points. I left the generator as it is so these results stay reproducible, and I'll fix it before the next data version.

## Serving the fine-tune with tokenwise

The adapter is merged into the weights (`tunewise export`), and the merged model is written in tokenwise's format by tokenwise's own exporter. tokenwise then serves it behind an OpenAI-style API, and the evaluation talks to that server (`scripts/eval_tokenwise.py`):

```
tunewise export checkpoints/lora-r16/best.pt models/lora-r16
python ../tokenwise/python/export_hf.py export models/lora-r16 models/lora-r16.tw
python scripts/check_tokenwise.py models/lora-r16 models/lora-r16.tw --tokenwise ../tokenwise/build/tokenwise.exe
python scripts/eval_tokenwise.py models/lora-r16.tw evals/runs/lora-r16 --tokenwise ../tokenwise/build/tokenwise.exe
```

**Check before trusting it.** `check_tokenwise.py` runs four test documents (prompt plus reference answer, 1,130 positions) through the merged model in PyTorch and through tokenwise. The largest logit difference is 1.3e-4, and the top token agrees at 1,130 of 1,130 positions ([`evals/tokenwise-logits-check.txt`](evals/tokenwise-logits-check.txt)).

**That check found two bugs in tokenwise's exporter**, both fixed there:

- **RoPE base.** The Hub's `config.json` for SmolLM2 has `rope_theta` at the top level, so the base model exported correctly. A model saved by transformers 5 keeps it inside `rope_parameters` instead. The exporter didn't find it there and fell back to 10,000 instead of 100,000. The fine-tune's logits were off by up to 14, with 981 of 1,130 top tokens agreeing.
- **Chat template.** transformers 5 saves the chat template as a separate `chat_template.jinja` file, so the exported model had no chat format, and the server answered 400.

On this CPU, tokenwise generated about 15 seconds per document under the same contention that slowed training, versus about 25 seconds or more for PyTorch `generate()`.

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
- [x] **M3 evals:** base vs fine-tuned vs Gemini, per field, type and layout, held-out layouts, latency and cost
- [ ] **M4 into tokenwise:** merge the adapter, export to tokenwise, check logits, quantize, serve through routewise
- [ ] **M5 ablations:** LoRA rank, data size, epochs, LoRA vs full fine-tuning
- [ ] **M6 write-up**
