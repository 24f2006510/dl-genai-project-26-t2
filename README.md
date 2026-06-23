# Smart MCQ Solver Challenge

**Student:** Hash  
**Roll No:** 21f1001234  
**Course:** BSDA2001P – Introduction to DL and GenAI  
**Batch:** May 2025 (T2 2026)  
**Competition:** [Smart MCQ Solver Challenge – Kaggle](https://www.kaggle.com/competitions/smart-mcq-solver-challenge)

---

## Task Description

Build AI systems that solve 5-option multiple choice questions (MCQs) by predicting the **top-3 most likely correct answers in ranked order**.

- **Input:** A question prompt + 5 options (A, B, C, D, E)
- **Output:** 3 ranked predictions (e.g., `B C A`)
- **Metric:** Mean Average Precision at 3 (MAP@3)

---

## Models

| # | Model | Type | Strategy |
|---|-------|------|----------|
| 1 | Bi-LSTM Scorer | From Scratch | Word embeddings + Bidirectional LSTM |
| 2 | BERT Fine-tuned | Pretrained | `bert-base-uncased` with MCQ head |
| 3 | DeBERTa-v3 | Pretrained (best) | `microsoft/deberta-v3-base` with mean pooling |

---

## Repository Structure

```
project/
├── notebooks/
│   ├── milestone1_eda_baseline.py    # EDA + dummy submission
│   ├── milestone2_lstm.ipynb         # LSTM training notebook
│   └── milestone3_transformers.ipynb # BERT + DeBERTa notebook
│
├── scripts/
│   ├── train_lstm_scratch.py   # Model 1: Bi-LSTM from scratch
│   ├── train_bert.py           # Model 2: BERT fine-tuned
│   └── train_deberta.py        # Model 3: DeBERTa-v3
│
├── data/                       # Not committed (add to .gitignore)
│
├── models/                     # Saved model checkpoints
│
├── reports/
│   ├── milestone1-report.pdf
│   ├── milestone2-report.pdf
│   └── milestone3-report.pdf
│
├── requirements.txt
└── README.md
```

---

## Setup

```bash
# Clone
git clone https://github.com/YourUsername/dl-genai-project-21f1001234.git
cd dl-genai-project-21f1001234

# Install dependencies
pip install -r requirements.txt

# Login to WandB
wandb login

# Run EDA
python notebooks/milestone1_eda_baseline.py

# Train Model 1 (LSTM)
python scripts/train_lstm_scratch.py

# Train Model 2 (BERT)
python scripts/train_bert.py

# Train Model 3 (DeBERTa)
python scripts/train_deberta.py
```

---

## Experiment Tracking

All runs tracked on Weights & Biases: `21f1001234-t22026`

| Run Name | Model | Val MAP@3 |
|----------|-------|-----------|
| bilstm-from-scratch | Bi-LSTM | TBD |
| bert-base-finetuned | BERT    | TBD |
| deberta-v3-base     | DeBERTa | TBD |

---

## Branching Strategy

```
main              ← stable, always working
├── milestone-1   ← EDA, baseline submission
├── milestone-2   ← LSTM from scratch + BERT
└── milestone-3   ← DeBERTa + WandB comparisons
```
