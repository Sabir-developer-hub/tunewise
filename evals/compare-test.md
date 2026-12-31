## test (100 documents)

### Overall

| run | fields correct | documents fully correct | valid JSON | seconds per doc |
|---|---|---|---|---|
| base 0-shot | 7.4% | 0% | 33% | 16.41 |
| base 1-shot | 26.9% | 4% | 67% | 15.81 |
| fine-tuned (0-shot) | 87.1% | 56% | 97% | 15.12 |
| Gemini 3.1 Flash-Lite | 99.2% | 93% | 100% | 3.22 |

### Outcomes (field counts)

| run | correct | wrong | missed | invented |
|---|---|---|---|---|
| base 0-shot | 68 | 49 | 796 | 6 |
| base 1-shot | 248 | 214 | 435 | 26 |
| fine-tuned (0-shot) | 805 | 52 | 59 | 8 |
| Gemini 3.1 Flash-Lite | 910 | 3 | 3 | 1 |

### Per document type

| group | base 0-shot | base 1-shot | fine-tuned (0-shot) | Gemini 3.1 Flash-Lite |
|---|---|---|---|---|
| invoice | 5.5% | 14.7% | 79.7% | 99.8% |
| purchase_order | 9.7% | 33.1% | 94.3% | 96.6% |
| receipt | 16.7% | 40.0% | 89.3% | 100.0% |
| shipping_notice | 1.7% | 38.9% | 96.0% | 100.0% |

### Per layout

| group | base 0-shot | base 1-shot | fine-tuned (0-shot) | Gemini 3.1 Flash-Lite |
|---|---|---|---|---|
| layout 0 | 10.8% | 41.3% | 92.5% | 98.8% |
| layout 1 | 8.5% | 28.6% | 90.5% | 98.6% |
| layout 2 | 5.0% | 17.4% | 88.7% | 99.5% |
| layout 3 | 5.1% | 18.8% | 76.7% | 100.0% |

### Per field

| field | base 0-shot | base 1-shot | fine-tuned (0-shot) | Gemini 3.1 Flash-Lite |
|---|---|---|---|---|
| `invoice.currency` | 4.0% | 20.0% | 92.0% | 100.0% |
| `invoice.customer` | 0.0% | 20.0% | 88.0% | 100.0% |
| `invoice.due_date` | 24.0% | 20.0% | 72.0% | 100.0% |
| `invoice.invoice_date` | 0.0% | 16.0% | 84.0% | 100.0% |
| `invoice.invoice_number` | 20.0% | 24.0% | 92.0% | 100.0% |
| `invoice.items[].amount` | 3.1% | 3.1% | 73.4% | 100.0% |
| `invoice.items[].description` | 3.1% | 4.7% | 78.1% | 100.0% |
| `invoice.items[].quantity` | 4.7% | 9.4% | 76.6% | 100.0% |
| `invoice.subtotal` | 0.0% | 24.0% | 76.0% | 100.0% |
| `invoice.tax` | 16.0% | 32.0% | 92.0% | 96.0% |
| `invoice.total` | 0.0% | 28.0% | 92.0% | 100.0% |
| `invoice.vendor` | 0.0% | 20.0% | 80.0% | 100.0% |
| `purchase_order.buyer` | 8.0% | 48.0% | 100.0% | 92.0% |
| `purchase_order.currency` | 4.0% | 8.0% | 92.0% | 84.0% |
| `purchase_order.delivery_date` | 32.0% | 24.0% | 80.0% | 100.0% |
| `purchase_order.order_date` | 4.0% | 28.0% | 96.0% | 100.0% |
| `purchase_order.po_number` | 0.0% | 32.0% | 100.0% | 100.0% |
| `purchase_order.supplier` | 8.0% | 32.0% | 96.0% | 100.0% |
| `purchase_order.total` | 12.0% | 60.0% | 96.0% | 100.0% |
| `receipt.card_last4` | 60.0% | 28.0% | 100.0% | 100.0% |
| `receipt.date` | 4.0% | 36.0% | 100.0% | 100.0% |
| `receipt.merchant` | 0.0% | 76.0% | 88.0% | 100.0% |
| `receipt.payment_method` | 0.0% | 20.0% | 96.0% | 100.0% |
| `receipt.time` | 4.0% | 28.0% | 52.0% | 100.0% |
| `receipt.total` | 32.0% | 52.0% | 100.0% | 100.0% |
| `shipping_notice.carrier` | 4.0% | 36.0% | 96.0% | 100.0% |
| `shipping_notice.destination` | 0.0% | 48.0% | 96.0% | 100.0% |
| `shipping_notice.origin` | 4.0% | 40.0% | 96.0% | 100.0% |
| `shipping_notice.packages` | 0.0% | 32.0% | 96.0% | 100.0% |
| `shipping_notice.ship_date` | 0.0% | 28.0% | 96.0% | 100.0% |
| `shipping_notice.tracking_number` | 4.0% | 44.0% | 96.0% | 100.0% |
| `shipping_notice.weight_kg` | 0.0% | 44.0% | 96.0% | 100.0% |

