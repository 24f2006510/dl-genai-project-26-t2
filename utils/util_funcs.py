import numpy as np
import pandas as pd
import re

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\s+', ' ', text)    #Removing unneccesory spaces
    text = text.strip()     #removing leading spaces
    return text

def ap_at_3(true, pred):
    for rank, p in enumerate(pred, start=1):
        if p == true:
            return 1.0/rank
    return 0.0

def map_at_3(trues, preds):
    ap_scores = [ap_at_3(t,p) for t,p in zip(trues, preds)]
    return float(np.mean(ap_scores))

def evaluate_predictions(df, predictions, answer_col='answer'):
    true_answers = df[answer_col].tolist()
    map3 = map_at_3(true_answers, predictions)
    top1 = sum(1 for t,p in zip(true_answers, predictions) if p[0]==t) / len(true_answers)
    top3 = sum(1 for t,p in zip(true_answers, predictions) if t in p) / len(true_answers)
    return {'map_at_3': round(map3, 6), 'top1_acc': round(top1, 6), 'top3_acc': round(top3, 6)}

def make_submission(test_df, predictions, id_col='id'):
    return pd.DataFrame({'id':test_df[id_col], 'prediction': [' '.join(p) for p in predictions]})
