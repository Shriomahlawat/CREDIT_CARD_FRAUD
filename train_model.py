# train_model.py
"""
Train a model on creditcardfraud.csv and save model.joblib and scaler.joblib.
Usage:
    python train_model.py
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score
import joblib
import os

DATA_FILE = "creditcardfraud.csv"
MODEL_OUT = "model.joblib"
SCALER_OUT = "scaler.joblib"

def main():
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(f"Put your dataset as '{DATA_FILE}' in the repo folder.")

    df = pd.read_csv(DATA_FILE)
    if 'Class' not in df.columns:
        raise ValueError("Dataset must contain a 'Class' column as the target (0 = non-fraud, 1 = fraud).")

    # For speed & to avoid memory issues, we optionally sample if extremely large.
    MAX_ROWS = 10000
    if len(df) > MAX_ROWS:
        df = df.groupby('Class', group_keys=False).apply(
            lambda x: x.sample(frac=min(1, MAX_ROWS/len(df)), random_state=42)
        )

    X = df.drop(columns=['Class'])
    y = df['Class']

    # Scale 'Time' and 'Amount' if present
    scaler = StandardScaler()
    cols_to_scale = [c for c in ['Time', 'Amount'] if c in X.columns]
    if cols_to_scale:
        X[cols_to_scale] = scaler.fit_transform(X[cols_to_scale])
    else:
        scaler = StandardScaler()
        scaler.fit(np.zeros((1,1)))  # placeholder

    # Drop non-numeric columns if any (typical dataset is numeric)
    non_numeric = X.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        print("Dropping non-numeric columns:", non_numeric)
        X = X.drop(columns=non_numeric)

    # Train-test split (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Use a fast, stable classifier as a starting point
    model = LogisticRegression(max_iter=1000, class_weight='balanced', solver='liblinear')
    print("Training model...")
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    print("Classification report:")
    print(classification_report(y_test, y_pred, digits=4))
    print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
    print("ROC AUC:", roc_auc_score(y_test, y_proba))
    print("Accuracy:", accuracy_score(y_test, y_pred))

    # Save
    joblib.dump(model, MODEL_OUT)
    joblib.dump(scaler, SCALER_OUT)
    print(f"Saved model -> {MODEL_OUT}")
    print(f"Saved scaler -> {SCALER_OUT}")

if __name__ == "__main__":
    main()
