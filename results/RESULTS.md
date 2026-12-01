# Results

Field-level micro scores (%), valid-JSON rates (%), median latency per document and API cost per 1,000 receipts (local runs = $0).

| Run | n | F1 | Precision | Recall | Doc exact match | Valid JSON first try | Valid JSON final | p50 latency (s) | Cost / 1k (USD) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base-qwen2.5-1.5b (mlx) | 100 | 30.0 | 25.7 | 36.1 | 0.0 | 97.0 | 98.0 | 3.76 | 0.0000 |
| gemini-3.5-flash-lite (gemini) | 100 | 90.0 | 87.8 | 92.2 | 43.0 | 99.0 | 100.0 | 0.94 | 0.5144 |
| lora-gguf-q4km-docker-cpu (receipt-extractor) | 100 | 92.5 | 91.4 | 93.7 | 56.0 | 99.0 | 100.0 | 3.88 | 0.0000 |
| lora-qwen2.5-1.5b (mlx + LoRA) | 100 | 92.8 | 91.8 | 93.9 | 57.0 | 99.0 | 100.0 | 2.86 | 0.0000 |

## Per-field F1 (%)

| Field | base-qwen2.5-1.5b | gemini-3.5-flash-lite | lora-gguf-q4km-docker-cpu | lora-qwen2.5-1.5b |
|---|---:|---:|---:|---:|
| item.name | 63.8 | 86.0 | 89.8 | 90.7 |
| item.quantity | 58.1 | 85.8 | 93.3 | 94.6 |
| item.unit_price | 10.2 | 76.9 | 91.3 | 90.5 |
| item.price | 14.2 | 94.3 | 95.8 | 94.8 |
| subtotal | 14.7 | 95.3 | 95.5 | 95.5 |
| tax | 6.9 | 97.7 | 95.5 | 94.4 |
| service_charge | 0.0 | 100.0 | 91.7 | 91.7 |
| discount | 12.1 | 70.6 | 92.3 | 92.3 |
| total | 17.6 | 98.4 | 97.9 | 97.9 |
| cash | 20.8 | 95.5 | 89.9 | 87.7 |
| change | 26.6 | 97.3 | 94.7 | 95.6 |
| credit_card | 2.8 | 90.9 | 71.0 | 73.3 |
| item_count | 20.4 | 73.3 | 69.1 | 75.9 |

![comparison](comparison.png)
