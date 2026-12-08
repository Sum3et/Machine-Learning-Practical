import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

sns.set_theme(style="whitegrid")

# Chapter 1: Pipeline Setup
plt.figure(figsize=(8, 3))
plt.barh(["1. Setup", "2. Cohort", "3. Split", "4A. Gini Tree", "4B. Entropy Tree", "5. Comparison"], list(range(1, 7)))
plt.title("Chapter 1: Cardiology Decision Tree Comparison (Gini vs. Entropy)")
plt.xlabel("Narrative Progression")
plt.tight_layout()
plt.show()

# Chapter 2: Load heart.csv & Visualize Cohort Balance
df = pd.read_csv("heart.csv")
target_col = "target" if "target" in df.columns else df.columns[-1]
y = (df[target_col] > 0).astype(int)
X = df.drop(columns=[target_col]).apply(pd.to_numeric, errors="coerce")

plt.figure(figsize=(6, 4.2))
ax = sns.countplot(x=y)
plt.xticks([0, 1], ["Absent (0)", "Present (1)"])
plt.title(f"Chapter 2: Patient Cohort Balance (n = {len(df)})")
plt.ylabel("Patient Count")
for p in ax.patches:
    ax.annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width() / 2.0, p.get_height()),
                ha="center", va="bottom", fontweight="bold")
plt.tight_layout()
plt.show()

# Chapter 3: Impute & Stratified Train/Test Split
imputer = SimpleImputer(strategy="median")
X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

X_train, X_test, y_train, y_test = train_test_split(
    X_imputed, y, test_size=0.25, random_state=42, stratify=y
)

plt.figure(figsize=(6, 4))
bars = plt.bar(["Training Set", "Held-Out Test Set"], [len(X_train), len(X_test)])
plt.title("Chapter 3: Stratified Train/Test Split (75% / 25%)")
plt.ylabel("Number of Patients")
for b in bars:
    plt.annotate(f"{int(b.get_height())}", (b.get_x() + b.get_width() / 2.0, b.get_height()),
                 ha="center", va="bottom", fontweight="bold")
plt.tight_layout()
plt.show()

# Chapter 4: Build & Plot Separate Gini and Entropy Trees
results = []
for crit in ["gini", "entropy"]:
    clf = DecisionTreeClassifier(criterion=crit, max_depth=4, random_state=42)
    clf.fit(X_train, y_train)

    plt.figure(figsize=(18, 8))
    plot_tree(
        clf,
        feature_names=X.columns,
        class_names=["Absent", "Present"],
        filled=True,
        rounded=True,
        fontsize=8
    )
    plt.title(f"Chapter 4: Decision Tree Logic Using {crit.upper()} (max_depth=4)")
    plt.tight_layout()
    plt.show()

    y_pred = clf.predict(X_test)
    results.append({
        "Criterion": crit.upper(),
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1": f1_score(y_test, y_pred, zero_division=0),
        "Depth": clf.get_depth(),
        "Leaves": clf.get_n_leaves()
    })

# Chapter 5: Compare Metrics
comp_df = pd.DataFrame(results)
print(comp_df.round(4).to_string(index=False))

df_metrics = comp_df[["Criterion", "Accuracy", "Precision", "Recall", "F1"]].melt(
    id_vars="Criterion", var_name="Metric", value_name="Score"
)
plt.figure(figsize=(8, 4.8))
ax = sns.barplot(data=df_metrics, x="Metric", y="Score", hue="Criterion")
plt.ylim(0, 1.12)
plt.title("Chapter 5: Gini vs. Entropy Across Diagnostic Metrics")
for p in ax.patches:
    h = p.get_height()
    if h > 0:
        ax.annotate(f"{h:.3f}", (p.get_x() + p.get_width() / 2.0, h),
                    ha="center", va="bottom", fontsize=8, fontweight="bold")
plt.tight_layout()
plt.show()
