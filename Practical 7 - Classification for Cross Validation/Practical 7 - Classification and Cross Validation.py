import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

plt.rcParams["figure.figsize"] = (7.2, 4.5)
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25

df = pd.read_csv("heart_disease.csv")
y = (df["Heart Disease Status"] == "Yes").astype(int)
X = df.drop(columns=["Heart Disease Status"])

# Step 1 Plot: Class Distribution
counts = df["Heart Disease Status"].value_counts()
fig, ax = plt.subplots()
bars = ax.bar(counts.index, counts.values, color=["#3B7EA1", "#D95F02"], width=0.45)
for b in bars:
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 140, f"{int(b.get_height()):,}", ha="center", fontweight="bold")
ax.set_title("P7 Step 1 — Heart Disease Target Balance (10,000 Records)")
ax.set_ylabel("Patients")
ax.set_ylim(0, 9200)
plt.tight_layout()
plt.show()

# Step 2 Plot: Top Missing Columns
missing_top = df.isnull().sum().sort_values(ascending=False).head(6)
fig, ax = plt.subplots()
ax.barh(missing_top.index[::-1], missing_top.values[::-1], color="#6C8EAD")
for i, v in enumerate(missing_top.values[::-1]):
    ax.text(v + 30, i, f"{int(v):,}", va="center", fontweight="bold")
ax.set_title("P7 Step 2 — Top Missing Value Counts Before Imputation")
ax.set_xlabel("Missing Rows")
plt.tight_layout()
plt.show()

# Step 3: Pipeline + KNN + Holdout Metrics Plot
num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

prep = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
knn = Pipeline([("prep", prep), ("knn", KNeighborsClassifier(n_neighbors=7))]).fit(X_train, y_train)

y_pred = knn.predict(X_test)
y_prob = knn.predict_proba(X_test)[:, 1]

metrics = {
    "Accuracy": accuracy_score(y_test, y_pred),
    "Precision": precision_score(y_test, y_pred, zero_division=0),
    "Recall": recall_score(y_test, y_pred, zero_division=0),
    "F1-Score": f1_score(y_test, y_pred, zero_division=0),
    "ROC-AUC": roc_auc_score(y_test, y_prob),
}
print("Holdout Metrics:", {k: round(v, 4) for k, v in metrics.items()})

fig, ax = plt.subplots()
bars = ax.bar(list(metrics.keys()), list(metrics.values()), color=["#2B8CBE", "#74A9CF", "#E34A33", "#FDBB84", "#31A354"], width=0.55)
for b in bars:
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{b.get_height():.3f}", ha="center", fontweight="bold")
ax.set_ylim(0, 1.0)
ax.set_ylabel("Score")
ax.set_title("P7 Step 3 — Holdout Metrics After Scaling & KNN (k=7)")
plt.tight_layout()
plt.show()

# Step 4A Plot: ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_prob)
fig, ax = plt.subplots()
ax.plot(fpr, tpr, color="#E34A33", lw=2.2, label=f"KNN ROC (AUC = {metrics['ROC-AUC']:.4f})")
ax.plot([0, 1], [0, 1], "--", color="gray", lw=1.2, label="Random Baseline")
ax.set_xlabel("False Positive Rate (1 - Specificity)")
ax.set_ylabel("True Positive Rate (Recall / Sensitivity)")
ax.set_title("P7 Step 4A — ROC Curve on Holdout Set")
ax.legend(loc="lower right")
plt.tight_layout()
plt.show()

# Step 4B Plot: 5-Fold Stratified CV
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_acc = cross_val_score(knn, X, y, cv=skf, scoring="accuracy")
cv_auc = cross_val_score(knn, X, y, cv=skf, scoring="roc_auc")
print(f"5-Fold CV Acc: {cv_acc.mean():.4f} (+/- {cv_acc.std():.4f}) | AUC: {cv_auc.mean():.4f} (+/- {cv_auc.std():.4f})")

folds = [f"Fold {i}" for i in range(1, 6)]
x = np.arange(len(folds))
w = 0.36
fig, ax = plt.subplots()
ax.bar(x - w / 2, cv_acc, w, label=f"CV Acc (Mean={cv_acc.mean():.4f})", color="#2B8CBE")
ax.bar(x + w / 2, cv_auc, w, label=f"CV AUC (Mean={cv_auc.mean():.4f})", color="#E34A33")
ax.set_xticks(x)
ax.set_xticklabels(folds)
ax.set_ylim(0, 1.0)
ax.set_ylabel("Score")
ax.set_title("P7 Step 4B — 5-Fold Stratified Cross-Validation")
ax.legend()
plt.tight_layout()
plt.show()
