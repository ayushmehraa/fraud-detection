"""
Train the final fraud model from the command line.

Run from the project root:
    python -m src.train
    python -m src.train --target-recall 0.85

Steps (same as notebooks/02_model_trainer.ipynb):
    1. load + clean the data, stratified train/test split, drop `Time`
    2. 5-fold out-of-fold probabilities on the TRAINING set
    3. choose the threshold that reaches the target recall (training data only)
    4. fit on the full training set, evaluate on the test set once
    5. save pipeline + threshold to models/fraud_model.joblib
"""

import argparse
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer 
from sklearn.base import clone
from sklearn.metrics import average_precision_score, precision_score, recall_score, confusion_matrix, precision_recall_curve
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import RobustScaler
from imblearn.over_sampling import SMOTE


# MAKE 'SRC' importable whether the project runs from notebooks or project root
PROJECT_ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.append(str(PROJECT_ROOT))

import importlib
import src.evaluate as ev

from src.evaluate import precision_at_recalls
from src.evaluate import find_threshold_for_recall


from src.data import clean_data, load_data
from src.features import split_data
from src.evaluate import evaluate_model
RANDOM_STATE = 42
TARGET_RECALL = 0.80

RF_PARAMS = dict(n_estimators=100, max_features="sqrt", min_samples_leaf=2,
                 random_state=RANDOM_STATE, n_jobs=-1)
XGB_PARAMS = dict(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8,
                  colsample_bytree=0.8, eval_metric="aucpr", tree_method="hist",
                  random_state=RANDOM_STATE, n_jobs=-1)

def get_cv():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def make_preprocessor()->ColumnTransformer:
    '''Scale Amount with RobustScaler, passthrough all other features'''
    return ColumnTransformer(
        [('amount_scaler', RobustScaler(),['Amount'])],
        remainder="passthrough"
    )

def build_pipeline(model, smote:bool=False)->ImbPipeline:
    '''Preprocessing and optional smote. SMOTE only while fitting'''
    steps=[('preprocessing',make_preprocessor())]
    if smote:
        steps.append(('smote',SMOTE(sampling_strategy=0.10,k_neighbors=5,random_state=5)))
    steps.append(("model",model))
    return ImbPipeline(steps)

def get_models(y_train)->dict:
    """All Candidates piplines compared in notebook, keyed by name"""
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    
    def lr(**kwargs):
        return LogisticRegression(max_iter=4000, random_state=RANDOM_STATE, **kwargs)
    
    return {
        "LR (no weights)": build_pipeline(lr()),
                "LR (balanced)": build_pipeline(lr(class_weight="balanced")),
                "LR + SMOTE": build_pipeline(lr(), smote=True),
                "RF": build_pipeline(RandomForestClassifier(**RF_PARAMS)),
                "RF + SMOTE": build_pipeline(RandomForestClassifier(**RF_PARAMS), smote=True),
                "XGBoost": build_pipeline(XGBClassifier(**XGB_PARAMS)),
                "XGBoost (pos weight)": build_pipeline(
                    XGBClassifier(**XGB_PARAMS, scale_pos_weight=scale_pos_weight)),
                "XGBoost + SMOTE": build_pipeline(XGBClassifier(**XGB_PARAMS), smote=True),
    }
    
def prepare_data():
    """Load, clean, split and drop `time`. return X_train, X_test, y_train, y_test."""
    df = load_data(path=PROJECT_ROOT/"Data"/"raw"/"creditcard.csv")
    clean_df = clean_data(df)
    X = clean_df.drop(columns="Class")
    y = clean_df["Class"]
    X_train, X_test, y_train, y_test = split_data(X,y)
    return (X_train.drop(columns = "Time"), X_test.drop(columns = "Time"), y_train, y_test)

    
def oof_probs(pipeline,X_data,y_data=None):
    '''All Can'''
    y_data = y_train if y_data is None else y_data
    cv = cv or get_cv()
    probs = cross_val_predict(pipeline, X_data, y_data, cv=cv, n_jobs=1, method="predict_proba")
    return probs[:,1]

def train_and_save(model_name:str = "XGBoost", target_recall = TARGET_RECALL)->dict:
    X_train, X_test, y_train, y_test = prepare_data()
        
    pipeline = get_models(y_train)[model_name]

    # threshold from training data only
    probs = oof_probs(pipeline, X_train, y_train)
    chosen = find_threshold_for_recall(y_train, probs, TARGET_RECALL)
    print(f"[{model_name}] OOF threshold {chosen['threshold']:.4f} | "
              f"precision {chosen['precision']:.3f} | recall {chosen['recall']:.3f}")
    
    # final test on full training set
    pipeline.fit(X_train,y_train)
    test_proba = pipeline.predict_proba(X_test)[:, 1]
    result = evaluate_model(y_test, test_proba, chosen['threshold'])
    print(f"[{model_name}] TEST precision {result['precision']:.3f} | "
              f"recall {result['recall']:.3f} | PR-AUC {result['pr_auc']:.3f} | "
              f"caught {result['tp']} missed {result['fn']} false alarms {result['fp']}")
    model_dir = PROJECT_ROOT/"models"
    out_path = model_dir/"fraud_model.joblib"
    joblib.dump(
        {
            "pipeline":pipeline,
            "threshold":chosen['threshold'],
            "target_recall":chosen['recall'],
            "features_columns":list(X_train.columns),
            "model_name":model_name,
            
        },
        out_path,
    )
    
    print("Model Saved")
    return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and save the fraud model.")
    parser.add_argument("--model", default="XGBoost", help="name of a model from get_models()")
    parser.add_argument("--target_recall", type=float, default=0.80)
    args = parser.parse_args()
    train_and_save(args.model, args.target_recall)