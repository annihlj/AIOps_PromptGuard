## PromptGuard Evaluation and Limitations

## Official ai4privacy test results

**Model evaluated** — Encoder Run 2 (XLM-RoBERTa with LoRA)  
**MLflow model version** — `promptguard` v1 (`champion`)

| Metric | Full test split | German subset |
| --- | ---: | ---: |
| Prompts evaluated | 31,385 | 7,920 |
| Block recall | 99.28% | 99.15% |
| False block rate among allow prompts | 0.04% | 0.16% |
| Macro F1 | 0.9672 | 0.9602 |

Both the full test split and the German subset met the evaluation targets of **at least 95% block recall** and **at most 5% false blocks among allow prompts**.

## Performance and failure modes

| Evaluation set | Metric | Result |
| --- | --- | ---: |
| ai4privacy validation split | Block recall | 99.3% |
| German evaluation set (600 examples) | Block recall | 89.5% (179 of 200) |
| German evaluation set (600 examples) | False block rate among allow cases | 5.0% (10 of 200) |

Block recall on the German evaluation set fell short of the **95% target**.

### Observed failure modes

- **Passwords in everyday language** accounted for 18 of the 21 missed block cases.
- **Demo check** assigned `WARN` to a Wi-Fi password and `BLOCK` to a legitimate order number.
- **Input truncation** limits the encoder to 128 tokens. Sensitive information beyond that limit can be missed.

## Trade-offs and data limitations

### Block threshold and latency

Lowering the block threshold could catch more sensitive inputs while also increasing the false block rate.

We benchmarked both models on the same Mac, processing one prompt at a time with six CPU threads.

| Model | p95 latency |
| --- | ---: |
| Encoder | 37.3 ms |
| Qwen3 | 182.4 ms |

### Data limitations

The ai4privacy dataset uses synthetic text, which only partially represents real chat inputs. Our German evaluation set helped identify specific failure modes. We also used these examples during model comparison and error analysis, so the reported scores may overestimate performance on new German prompts.

## Next steps

- **Expand the German evaluation set** with passwords and PINs phrased in everyday language, as well as legitimate order and ticket numbers.
- **Evaluate targeted rules** for detecting clearly identifiable credentials.
- **Compare block thresholds** on validation data using block recall and the false block rate.
- **Test the revised system** on fresh, independent examples held out from model comparison and threshold tuning.
