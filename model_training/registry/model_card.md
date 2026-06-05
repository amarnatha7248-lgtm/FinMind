# FinMind Model Card

## Model details

| Field | Value |
|---|---|
| Base model | Mistral-7B-Instruct-v0.2 |
| Fine-tuning method | QLoRA (4-bit quantisation + LoRA r=16) |
| Training data | FinMind instruction dataset (synthetic + anonymised transactions) |
| Primary use case | Personal financial advice in Indian context (INR, UPI, GST) |

## Intended use

- Answering natural-language questions about a user's spending and savings
- Generating personalised budget plans
- Tracking financial goals and suggesting corrective actions

## Out-of-scope

- General-purpose chat (not optimised for non-finance domains)
- Investment advice that requires SEBI-registered advisor credentials
- Real-time stock/crypto price queries

## Performance (v0.1)

| Metric | Score |
|---|---|
| Finance QA accuracy | TBD after first eval run |
| Budget plan coherence (human eval) | TBD |
| Hallucination rate | TBD |

## Training details

See `finetune/config.yaml` for full hyperparameters.

## Limitations

- Model responses must always be shown with a disclaimer that they are not certified financial advice.
- Performance degrades for users with fewer than 3 months of transaction history.

## Version history

| Version | Date | Notes |
|---|---|---|
| v0.1.0 | TBD | Initial fine-tune on synthetic data |
