import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

def main():
    print("=== TASK 1: Data Understanding & Preprocessing ===")
    # 1. Load data
    df = pd.read_csv('heart.csv')

    # 2. Print first 5 records
    print("\n--- First 5 Records ---")
    print(df.head())

    # 3. Identify features and target
    target_col = 'target'
    numerical_features = df.select_dtypes(include=[np.number]).columns.tolist()
    if target_col in numerical_features:
        numerical_features.remove(target_col)

    print(f"\n--- Feature Identification ---")
    print(f"Target variable: {target_col}")
    print(f"Numerical features: {numerical_features}")

    # 4. Check missing values
    print("\n--- Missing Values ---")
    print(df.isnull().sum())

    # 5. Split data
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print("\nData split into 80% train, 20% test.")

    print("\n=== TASK 2: Model Development ===")
    # 1. Train classifier
    print("Training Random Forest Classifier...")
    clf = RandomForestClassifier(random_state=42)
    clf.fit(X_train, y_train)

    # 2. Evaluate
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy Score: {acc:.4f}")

    # 3. Save model
    joblib.dump(clf, 'model.pkl')
    print("Model saved to model.pkl")

if __name__ == "__main__":
    main()
