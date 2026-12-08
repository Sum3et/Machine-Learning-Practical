import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Page 1: Pipeline Overview
plt.figure(figsize=(8, 3))
plt.barh(["1. Setup", "2A. Missingness", "2B. Risk Story", "3. Encoding", "4. Tree", "5A. Drivers", "5B. Results"], list(range(1, 8)))
plt.title("Chapter 1: Titanic Survival & Risk Pipeline")
plt.tight_layout()
plt.show()

df = sns.load_dataset("titanic")
features = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]

# Page 2: Missing Values Story
plt.figure(figsize=(7, 4.5))
missing_counts = df[features].isna().sum()
sns.barplot(x=missing_counts.values, y=missing_counts.index)
plt.title("Chapter 2A: Missing Values That Require Imputation Before Modeling")
plt.xlabel("Number of Missing Rows")
plt.tight_layout()
plt.show()

# Page 3: Survival Rate Story by Class and Sex
plt.figure(figsize=(7, 4.5))
sns.barplot(data=df, x="pclass", y="survived", hue="sex", errorbar=None)
plt.title("Chapter 2B: Survival Probability Differs Sharply by Sex and Class")
plt.ylabel("Survival Rate")
plt.tight_layout()
plt.show()

# Page 4: Preprocessing & Feature Expansion Story
X = df[features]
y = df["survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

num_features = ["age", "sibsp", "parch", "fare"]
cat_features = ["pclass", "sex", "embarked"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", SimpleImputer(strategy="median"), num_features),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), cat_features)
    ]
)

X_train_processed = preprocessor.fit_transform(X_train)
encoded_feature_names = preprocessor.get_feature_names_out()

plt.figure(figsize=(6.5, 4.2))
plt.bar(["Original Features", "Model-Ready Features"], [len(features), len(encoded_feature_names)])
plt.title("Chapter 3: One-Hot Encoding Expands Categorical Columns for Trees")
plt.ylabel("Column Count")
plt.tight_layout()
plt.show()

# Page 5: Decision Tree Structure
clf = DecisionTreeClassifier(criterion="gini", max_depth=4, random_state=42)
clf.fit(X_train_processed, y_train)

plt.figure(figsize=(18, 8))
plot_tree(
    clf,
    feature_names=encoded_feature_names,
    class_names=["Died", "Survived"],
    filled=True,
    rounded=True,
    fontsize=8
)
plt.title("Chapter 4: Pruned Decision Tree Rules (max_depth=4)")
plt.tight_layout()
plt.show()

# Evaluate on test data
X_test_processed = preprocessor.transform(X_test)
y_pred = clf.predict(X_test_processed)
print(f"Test Accuracy: {accuracy_score(y_test, y_pred):.4f}\n")
print(classification_report(y_test, y_pred, target_names=["Died", "Survived"]))

# Page 6: Feature Importances Story
importances = clf.feature_importances_
top_idx = importances.argsort()[-8:][::-1]

plt.figure(figsize=(7.5, 4.8))
sns.barplot(x=importances[top_idx], y=encoded_feature_names[top_idx])
plt.title("Chapter 5A: Top Features Driving Survival Predictions")
plt.xlabel("Feature Importance")
plt.tight_layout()
plt.show()

# Page 7: Confusion Matrix Story
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=["Died", "Survived"], yticklabels=["Died", "Survived"])
plt.title("Chapter 5B: Test Set Confusion Matrix")
plt.xlabel("Predicted Outcome")
plt.ylabel("Actual Outcome")
plt.tight_layout()
plt.show()
