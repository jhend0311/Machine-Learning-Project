# ============================================================
# MDS640 - Digit "3" vs Not-3: get metrics + plots (no fluff)
# ============================================================

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_openml
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    roc_auc_score,
    classification_report,
)

# ---------- settings you can change ----------
SEED = 42
CV_FOLDS = 3
TARGET_PRECISION = 0.90          # for threshold tuning
ROC_IMG = "roc_curve.png"
CM_IMG = "confusion_matrix.png"
METRICS_JSON = "metrics.json"

# ---------- 1) load MNIST and make labels: is digit == 3 ? ----------
print("Loading MNIST… (first run may download)")
mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
X = mnist["data"].astype(np.float32)
y = (mnist["target"].astype(str) == "3")  # True for "3", else False

# Train on 60k, test on 10k (classic MNIST split)
X_train, X_test = X[:60000], X[60000:]
y_train, y_test = y[:60000], y[60000:]

# ---------- 2) model: scaler + logistic regression ----------
# Why this choice?
# - Fast, strong baseline for linear decision boundary
# - Standardize features (pixels)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

clf = Pipeline([
    # MNIST is a dense array here, so use the normal scaler
    ("scaler", StandardScaler()),
    ("logreg", LogisticRegression(
        random_state=42,
        solver="lbfgs",   # more stable here than 'saga'
        max_iter=3000,    # give it time to converge
        n_jobs=-1         # use all cores
    )),
])


print("Fitting model on 60,000 training images…")
clf.fit(X_train, y_train)

# ---------- 3) cross-validated metrics on training set ----------
# cross_val_predict gives *out-of-fold* predictions (fairer than in-sample)
print(f"Cross-validating with {CV_FOLDS} folds…")
y_train_pred = cross_val_predict(clf, X_train, y_train, cv=CV_FOLDS, method="predict")
y_train_scores = cross_val_predict(clf, X_train, y_train, cv=CV_FOLDS, method="decision_function")

cm = confusion_matrix(y_train, y_train_pred)
precision = precision_score(y_train, y_train_pred, zero_division=0)
recall = recall_score(y_train, y_train_pred, zero_division=0)
f1 = f1_score(y_train, y_train_pred, zero_division=0)

fpr, tpr, thresholds = roc_curve(y_train, y_train_scores)
auc = roc_auc_score(y_train, y_train_scores)

# ---------- 4) accuracy on held-out test set (10,000 images) ----------
y_test_pred = clf.predict(X_test)
test_accuracy = accuracy_score(y_test, y_test_pred)

# ---------- 5) threshold tuning (hit target precision, report recall tradeoff) ----------
# Default LR threshold is 0.0. We sweep to reach TARGET_PRECISION.
best_threshold = 0.0
best_precision = precision
best_recall = recall

# thresholds returned by roc_curve are decision-function cutoffs (low→high)
for th in np.unique(thresholds):
    preds = (y_train_scores >= th)
    p = precision_score(y_train, preds, zero_division=0)
    r = recall_score(y_train, preds, zero_division=0)
    if p >= TARGET_PRECISION:
        best_threshold, best_precision, best_recall = float(th), float(p), float(r)
        break

# ---------- 6) plots ----------
# ROC curve
plt.figure()
plt.plot(fpr, tpr, linewidth=2, label="AUC = {:.4f}".format(auc))
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve – Digit 3 vs Not-3 (LogReg)")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(ROC_IMG, dpi=200)
plt.close()

# Confusion matrix (counts)
plt.figure()
im = plt.imshow(cm, interpolation="nearest")
plt.title("Confusion Matrix (CV on training set)")
plt.xticks([0, 1], ["Not 3", "Is 3"])
plt.yticks([0, 1], ["Not 3", "Is 3"])
for i in range(2):
    for j in range(2):
        plt.text(j, i, str(cm[i, j]), ha="center", va="center")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.colorbar(im, fraction=0.046, pad=0.04)
plt.tight_layout()
plt.savefig(CM_IMG, dpi=200)
plt.close()

# ---------- 7) dump everything you need ----------
metrics = {
    "test_accuracy": round(float(test_accuracy), 6),
    "cv_precision": round(float(precision), 6),
    "cv_recall": round(float(recall), 6),
    "cv_f1": round(float(f1), 6),
    "roc_auc": round(float(auc), 6),
    "threshold_tuning": {
        "target_precision": TARGET_PRECISION,
        "chosen_threshold": round(best_threshold, 6),
        "precision_at_threshold": round(best_precision, 6),
        "recall_at_threshold": round(best_recall, 6),
    },
    "confusion_matrix_counts": {
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
    },
    "images": {
        "roc_curve": ROC_IMG,
        "confusion_matrix": CM_IMG,
    }
}

with open(METRICS_JSON, "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)

# ---------- 8) console summary (copy/paste into your report) ----------
print("\n===== SUMMARY (copy these into your report) =====")
print("Test Accuracy (10k hold-out): {:.4f}".format(test_accuracy))
print("CV Precision: {:.4f}".format(precision))
print("CV Recall:    {:.4f}".format(recall))
print("CV F1:        {:.4f}".format(f1))
print("ROC AUC:      {:.4f}".format(auc))
print("Threshold tuning → target precision {:.2f}".format(TARGET_PRECISION))
print("  Chosen threshold: {:.4f}".format(best_threshold))
print("  Precision @ thr:  {:.4f}".format(best_precision))
print("  Recall @ thr:     {:.4f}".format(best_recall))
print("Confusion matrix (CV):")
print(cm)
print("Saved plots:", ROC_IMG, ",", CM_IMG)
print("All numbers saved to:", METRICS_JSON)

# ---------- 9) optional: detailed per-class report (not required but handy) ----------
print("\nPer-class classification report (CV on train):")
print(classification_report(y_train, y_train_pred, target_names=["Not 3", "Is 3"], zero_division=0))


## ============================================================
## Seeing which digits the model was confusing with "3"
## ============================================================

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import numpy as np
import matplotlib.pyplot as plt

# Reload MNIST targets as their true 0–9 digits
mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
X_all = mnist["data"].astype(np.float32)
y_all = mnist["target"].astype(int)

# Split the same way as before
X_train_full, X_test_full = X_all[:60000], X_all[60000:]
y_train_full, y_test_full = y_all[:60000], y_all[60000:]

# Use your trained pipeline
print("\nGenerating full 10-class confusion matrix (0–9)…")
y_pred_full = clf.predict(X_test_full)

# Create and save the confusion matrix
cm_full = confusion_matrix(y_test_full, y_pred_full)

disp = ConfusionMatrixDisplay(confusion_matrix=cm_full,
                              display_labels=np.arange(10))
disp.plot(cmap=plt.cm.Blues, values_format="d")
plt.title("Full Confusion Matrix (Digits 0–9)")
plt.tight_layout()
plt.savefig("full_confusion_matrix.png", dpi=220)
plt.show()

# Print the confusion row for "3" so you can analyze it directly
row_3 = cm_full[3]
print("\nConfusion counts for TRUE digit 3:")
for digit, count in enumerate(row_3):
    print(f"Predicted {digit}: {count}")

