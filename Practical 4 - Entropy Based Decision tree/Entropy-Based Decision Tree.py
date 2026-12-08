import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Page 1: Setting the Stage
plt.figure(figsize=(8, 3))
plt.barh(["1. Setup", "2. Data Story", "3. Split", "4A. Tree", "4B. Info Gain", "5. Results"], [1, 2, 3, 4, 5, 6])
plt.title("Chapter 1: Iris Entropy Analysis Pipeline")
plt.xlabel("Narrative Progression")
plt.tight_layout()
plt.show()

# Page 2: The Botanical Landscape
iris = load_iris(as_frame=True)
df_iris = iris.frame
df_iris["species"] = df_iris["target"].map(dict(enumerate(iris.target_names)))

g = sns.pairplot(df_iris, hue="species", corner=True)
g.figure.suptitle("Chapter 2: Petal Dimensions Separate Species Far More Clearly Than Sepals", y=1.02)
plt.show()

X = iris.data
y = iris.target
feature_names = iris.feature_names
class_names = iris.target_names

# Page 3: Fair Ground Rules (Stratified Train/Test Split)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

split_summary = pd.DataFrame({
    "Class": list(class_names) * 2,
    "Split": ["Train"] * 3 + ["Test"] * 3,
    "Count": [list(y_train).count(i) for i in range(3)] + [list(y_test).count(i) for i in range(3)]
})

plt.figure(figsize=(7, 4.5))
sns.barplot(data=split_summary, x="Class", y="Count", hue="Split")
plt.title("Chapter 3: Equal Class Proportions Across Train and Test Sets")
plt.tight_layout()
plt.show()

# Train Entropy Tree & compute Root Information Gain
clf_iris = DecisionTreeClassifier(criterion="entropy", random_state=42)
clf_iris.fit(X_train, y_train)

tree = clf_iris.tree_
root_feature = feature_names[tree.feature[0]]
root_threshold = tree.threshold[0]
H_parent = tree.impurity[0]
n_total = tree.n_node_samples[0]
left_child, right_child = tree.children_left[0], tree.children_right[0]
H_left, n_left = tree.impurity[left_child], tree.n_node_samples[left_child]
H_right, n_right = tree.impurity[right_child], tree.n_node_samples[right_child]
H_children = (n_left / n_total) * H_left + (n_right / n_total) * H_right
info_gain = H_parent - H_children

print(f"Root Split: {root_feature} <= {root_threshold:.2f} | Info Gain: {info_gain:.4f}")

# Page 4: The Decision Tree Structure
plt.figure(figsize=(15, 8))
plot_tree(
    clf_iris,
    feature_names=feature_names,
    class_names=class_names,
    filled=True,
    rounded=True,
    fontsize=9
)
plt.title("Chapter 4A: How the Entropy Tree Classifies Iris Flowers")
plt.tight_layout()
plt.show()

# Page 5: Information Gain at the Root Split
stages = ["Parent Entropy H(S)", "Weighted Child Entropy", "Information Gain"]
values = [H_parent, H_children, info_gain]

plt.figure(figsize=(7, 4.5))
ax = sns.barplot(x=stages, y=values)
plt.title(f"Chapter 4B: Root Split ({root_feature} <= {root_threshold:.2f}) Drops Uncertainty")
plt.ylabel("Entropy (bits)")
for i, v in enumerate(values):
    ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontweight="bold")
plt.tight_layout()
plt.show()

# Page 6: Evaluation on Unseen Test Flowers
y_pred = clf_iris.predict(X_test)
print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.4f}")
print(classification_report(y_test, y_pred, target_names=class_names))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
plt.title("Chapter 5: Test Predictions vs. Actual Species")
plt.xlabel("Predicted Species")
plt.ylabel("Actual Species")
plt.tight_layout()
plt.show()
