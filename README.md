# tunewise

[![CI](https://github.com/Sabir-developer-hub/tunewise/actions/workflows/ci.yml/badge.svg)](https://github.com/Sabir-developer-hub/tunewise/actions/workflows/ci.yml)

Fine-tuning a 135M-parameter language model to turn business documents into JSON, on a laptop CPU, with my own LoRA and training loop (no `peft`, no `trl`, no trainer class). The model is [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), the same one my C++ inference engine [tokenwise](https://github.com/Sabir-developer-hub/tokenwise) runs.

**Status:** milestone 1 of 6 (data, scorer and base-model baseline). See the [roadmap](#roadmap).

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

The base model mostly writes its own JSON: renamed keys (`shipping_date`, `destinations`), dates copied as printed, and lists that repeat until the token limit. One example in the prompt (1-shot) fixes the key names. Fine-tuning starts in milestone 2.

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
```

The model is loaded from the local Hugging Face cache (`local_files_only`). Download it once with `huggingface-cli download HuggingFaceTB/SmolLM2-135M-Instruct`.

## Roadmap

- [x] **M1 data and baseline:** document generator, field scorer, base-model baseline
- [ ] **M2 LoRA and training loop:** own LoRA layers, loss on answer tokens only, gradient accumulation, schedule, exact resume
- [ ] **M3 evals:** base vs fine-tuned vs Gemini, per field, type and layout, held-out layouts, latency and cost
- [ ] **M4 into tokenwise:** merge the adapter, export to tokenwise, check logits, quantize, serve through routewise
- [ ] **M5 ablations:** LoRA rank, data size, epochs, LoRA vs full fine-tuning
- [ ] **M6 write-up**
