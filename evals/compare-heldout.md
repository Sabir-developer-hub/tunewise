## heldout (100 documents)

### Overall

| run | fields correct | documents fully correct | valid JSON | seconds per doc |
|---|---|---|---|---|
| base 0-shot | 8.4% | 0% | 24% | 11.38 |
| fine-tuned (0-shot) | 85.1% | 51% | 99% | 15.74 |
| Gemini 3.1 Flash-Lite | 98.9% | 90% | 100% | 1.39 |

### Outcomes (field counts)

| run | correct | wrong | missed | invented |
|---|---|---|---|---|
| base 0-shot | 78 | 61 | 782 | 5 |
| fine-tuned (0-shot) | 793 | 97 | 29 | 13 |
| Gemini 3.1 Flash-Lite | 916 | 4 | 2 | 4 |

### Per document type

| group | base 0-shot | fine-tuned (0-shot) | Gemini 3.1 Flash-Lite |
|---|---|---|---|
| invoice | 2.6% | 75.2% | 99.1% |
| purchase_order | 17.7% | 90.9% | 96.6% |
| receipt | 24.0% | 90.0% | 100.0% |
| shipping_notice | 0.0% | 99.4% | 100.0% |

### Per layout

| group | base 0-shot | fine-tuned (0-shot) | Gemini 3.1 Flash-Lite |
|---|---|---|---|
| layout 4 | 8.4% | 85.1% | 98.9% |

### Per field

| field | base 0-shot | fine-tuned (0-shot) | Gemini 3.1 Flash-Lite |
|---|---|---|---|
| `invoice.currency` | 0.0% | 96.0% | 100.0% |
| `invoice.customer` | 0.0% | 96.0% | 100.0% |
| `invoice.due_date` | 28.0% | 64.0% | 100.0% |
| `invoice.invoice_date` | 0.0% | 96.0% | 100.0% |
| `invoice.invoice_number` | 0.0% | 92.0% | 100.0% |
| `invoice.items[].amount` | 0.0% | 59.7% | 100.0% |
| `invoice.items[].description` | 0.0% | 59.7% | 100.0% |
| `invoice.items[].quantity` | 0.0% | 80.6% | 100.0% |
| `invoice.subtotal` | 0.0% | 52.0% | 100.0% |
| `invoice.tax` | 16.0% | 84.0% | 84.0% |
| `invoice.total` | 0.0% | 88.0% | 100.0% |
| `invoice.vendor` | 0.0% | 96.0% | 100.0% |
| `purchase_order.buyer` | 20.0% | 92.0% | 100.0% |
| `purchase_order.currency` | 4.0% | 92.0% | 76.0% |
| `purchase_order.delivery_date` | 24.0% | 80.0% | 100.0% |
| `purchase_order.order_date` | 4.0% | 100.0% | 100.0% |
| `purchase_order.po_number` | 12.0% | 92.0% | 100.0% |
| `purchase_order.supplier` | 24.0% | 96.0% | 100.0% |
| `purchase_order.total` | 36.0% | 84.0% | 100.0% |
| `receipt.card_last4` | 64.0% | 96.0% | 100.0% |
| `receipt.date` | 12.0% | 92.0% | 100.0% |
| `receipt.merchant` | 24.0% | 100.0% | 100.0% |
| `receipt.payment_method` | 4.0% | 100.0% | 100.0% |
| `receipt.time` | 8.0% | 72.0% | 100.0% |
| `receipt.total` | 32.0% | 80.0% | 100.0% |
| `shipping_notice.carrier` | 0.0% | 100.0% | 100.0% |
| `shipping_notice.destination` | 0.0% | 100.0% | 100.0% |
| `shipping_notice.origin` | 0.0% | 96.0% | 100.0% |
| `shipping_notice.packages` | 0.0% | 100.0% | 100.0% |
| `shipping_notice.ship_date` | 0.0% | 100.0% | 100.0% |
| `shipping_notice.tracking_number` | 0.0% | 100.0% | 100.0% |
| `shipping_notice.weight_kg` | 0.0% | 100.0% | 100.0% |

