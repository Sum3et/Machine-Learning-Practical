import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

plt.rcParams["figure.figsize"] = (7.2, 4.5)
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25

df = pd.read_csv("Wine dataset.csv")
df.columns = [c.strip() for c in df.columns]

# Step 1 Plot: Scatter
fig, ax = plt.subplots()
for cls, grp in df.groupby("class"):
    ax.scatter(grp["Alcohol"], grp["Flavanoids"], label=f"Class {cls}", edgecolor="k", s=55, alpha=0.85)
ax.set_xlabel("Alcohol")
ax.set_ylabel("Flavanoids")
ax.set_title("P9 Step 1 — Wine Dataset Scatter (Alcohol vs. Flavanoids)")
ax.legend()
plt.tight_layout()
plt.show()

X = df[["Alcohol", "Flavanoids"]].values
y = df["class"].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

# Step 2 Plot: K = 1 (High Variance)
knn_k1 = Pipeline([("sc", StandardScaler()), ("knn", KNeighborsClassifier(n_neighbors=1))]).fit(X_train, y_train)
fig, ax = plt.subplots()
DecisionBoundaryDisplay.from_estimator(knn_k1, X_train, cmap=plt.cm.Pastel1, response_method="predict", ax=ax)
ax.scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap=plt.cm.Set1, edgecolor="k", s=50)
ax.set_xlabel("Alcohol")
ax.set_ylabel("Flavanoids")
ax.set_title(
    f"P9 Step 2 — K = 1 (High Variance): Train {accuracy_score(y_train, knn_k1.predict(X_train)):.2f} | "
    f"Test {accuracy_score(y_test, knn_k1.predict(X_test)):.2f}"
)
plt.tight_layout()
plt.show()

# Step 3 Plot: K = 30 (High Bias)
knn_k30 = Pipeline([("sc", StandardScaler()), ("knn", KNeighborsClassifier(n_neighbors=30))]).fit(X_train, y_train)
fig, ax = plt.subplots()
DecisionBoundaryDisplay.from_estimator(knn_k30, X_train, cmap=plt.cm.Pastel1, response_method="predict", ax=ax)
ax.scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap=plt.cm.Set1, edgecolor="k", s=50)
ax.set_xlabel("Alcohol")
ax.set_ylabel("Flavanoids")
ax.set_title(
    f"P9 Step 3 — K = 30 (High Bias): Train {accuracy_score(y_train, knn_k30.predict(X_train)):.2f} | "
    f"Test {accuracy_score(y_test, knn_k30.predict(X_test)):.2f}"
)
plt.tight_layout()
plt.show()

# Step 4 Plot: 10-Fold CV Sweep Across K
cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
k_values = [1, 3, 5, 11, 21, 30]
tr_s, te_s, cv_m, cv_sd = [], [], [], []
for k in k_values:
    pipe = Pipeline([("sc", StandardScaler()), ("knn", KNeighborsClassifier(n_neighbors=k))])
    sc = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy")
    pipe.fit(X_train, y_train)
    tr_s.append(accuracy_score(y_train, pipe.predict(X_train)))
    te_s.append(accuracy_score(y_test, pipe.predict(X_test)))
    cv_m.append(sc.mean())
    cv_sd.append(sc.std())
    print(f"K={k:2d} | Train: {tr_s[-1]:.4f} | Test: {te_s[-1]:.4f} | 10-Fold CV: {cv_m[-1]:.4f} (+/- {cv_sd[-1]:.4f})")

fig, ax = plt.subplots()
ax.plot(k_values, tr_s, "o-", label="Train Accuracy")
ax.plot(k_values, te_s, "s-", label="Test Accuracy")
ax.errorbar(k_values, cv_m, yerr=cv_sd, fmt="^--", capsize=4, label="10-Fold CV Mean ± SD")
ax.set_xlabel("Number of Neighbors (K)")
ax.set_ylabel("Accuracy")
ax.set_title("P9 Step 4 — Bias-Variance Sweep Across K (10-Fold CV)")
ax.legend()
plt.tight_layout()
plt.show()
