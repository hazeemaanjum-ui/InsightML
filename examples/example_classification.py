"""
Example: train a small RandomForest on Iris and plot results with VisAI.
"""
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from visai import (plot_learning_curve, plot_confusion_matrix,
                   plot_roc_curve, plot_pr_curve, plot_feature_importance)
import numpy as np

def main():
    data = load_iris()
    X = data.data
    y = (data.target == 2).astype(int)  # binary: class 2 vs rest
    feature_names = data.feature_names

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # Simulate a learning curve by changing max_depth
    train_errors = []
    val_errors = []
    for depth in range(1, 11):
        m = RandomForestClassifier(n_estimators=20, max_depth=depth, random_state=42)
        m.fit(X_train, y_train)
        train_errors.append(1 - m.score(X_train, y_train))
        val_errors.append(1 - m.score(X_test, y_test))

    plot_learning_curve(train_errors, val_errors, metric_name="error", title="Simulated Learning Curve")

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print("Test accuracy:", accuracy_score(y_test, y_pred))

    labels = ["not class2", "class2"]
    plot_confusion_matrix(y_test, y_pred, labels=labels, normalize=False, title="Confusion Matrix")

    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
        plot_roc_curve(y_test, y_proba, title="ROC - class2 vs rest")
        plot_pr_curve(y_test, y_proba, title="PR - class2 vs rest")

    plot_feature_importance(model, feature_names=feature_names, top_n=4, title="Top features")

if __name__ == "__main__":
    main()
