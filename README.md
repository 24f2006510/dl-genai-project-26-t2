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
│   ├── milestone1.ipynb    # EDA + dummy submission
│   ├── milestone2.ipynb    # cross and bi encoders training notebook
│   └── milestone3.ipynb    # RAG notebook
│
├── milestones/
│   ├── milestone1_solutions.ipynb   # Solutions File for Milestone 1 problems
│   ├── milestone2_solutions.ipynb   # Solutions File for Milestone 2 problems
│   ├── milestone3_solutions.ipynb   # Solutions File for Milestone 3 problems
│   ├── milestone4_solutions.ipynb   # Solutions File for Milestone 4 problems
│   └── milestone5_solutions.ipynb   # Solutions File for Milestone 5 problems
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
├── utils/                      #Util Functions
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
| tfidf Baseline | tfidf-cosine_sim | 0.28 |
| Word2Vec Baseline | tfidf-cosine_sim    | 0.31 |
| M2A-sentence-transformer-biencoder | all-MiniLM-L6-v2 | 0.42 |
| M2B-biencoder-crossencoder-reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 | 0.46 |
| M3-RAG-pipeline-faiss | RAG (all-MiniLM-L6-v2) | 0.99 |

 

---

## Branching Strategy

```
main              ← stable, always working
├── milestone-1   ← EDA, baseline submission
├── milestone-2   ← BERT, bi-encoder, cross-encoder
|── milestone-3   ← RAG (all-MiniLM-L6-v2)
└── milestone-4   ← LoRA Finetune RAG
```

---

## Git Commands
```bash
git checkout -b branch

git add .

git commit -m "Milestone ....."

git push origin branch

git checkout main

git merge branch

```
