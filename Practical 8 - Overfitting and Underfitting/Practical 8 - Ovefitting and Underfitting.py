import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier

plt.rcParams["figure.figsize"] = (7.2, 4.5)
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25

tcol = "Maximum temperature (Degree C)"
df = pd.read_csv("australianweather.csv").dropna(subset=[tcol]).copy()
df["date"] = pd.to_datetime(df[["Year", "Month", "Day"]])
df = df.sort_values("date").reset_index(drop=True)
q75 = df[tcol].quantile(0.75)

# Step 1 Plot: Temperature Series + High-Heat Threshold
fig, ax = plt.subplots()
ax.plot(df["date"], df[tcol], color="#59A14F", alpha=0.55, lw=0.8, label="Daily Max Temp (°C)")
ax.axhline(q75, color="#E15759", linestyle="--", lw=1.6, label=f"75th Pct Threshold ({q75:.1f}°C)")
ax.set_title("P8 Step 1 — Daily Max Temperature & High-Heat Threshold")
ax.set_xlabel("Date")
ax.set_ylabel("Max Temp (°C)")
ax.legend(loc="upper right")
plt.tight_layout()
plt.show()

# Step 2 Plot: Persistence Scatter
df["high_heat"] = (df[tcol] >= q75).astype(int)
df["prev_1d"] = df[tcol].shift(1)
df["prev_3d_mean"] = df[tcol].shift(1).rolling(3).mean()
df["prev_7d_mean"] = df[tcol].shift(1).rolling(7).mean()
df["doy"] = df["date"].dt.dayofyear
df_m = df.dropna(subset=["prev_1d", "prev_3d_mean", "prev_7d_mean"]).copy()

fig, ax = plt.subplots()
ax.scatter(df_m["prev_1d"], df_m[tcol], c=df_m["high_heat"], cmap="coolwarm", alpha=0.35, s=12)
ax.set_xlabel("Previous Day Max Temp (°C)")
ax.set_ylabel("Current Day Max Temp (°C)")
ax.set_title("P8 Step 2 — Day-to-Day Temperature Persistence (Colored by High-Heat)")
plt.tight_layout()
plt.show()

# Step 3 Plot: Depth Sweep 1..14
features = ["Year", "Month", "Day", "doy", "prev_1d", "prev_3d_mean", "prev_7d_mean"]
X_train, X_test, y_train, y_test = train_test_split(
    df_m[features], df_m["high_heat"], test_size=0.25, random_state=42, stratify=df_m["high_heat"]
)

depths = list(range(1, 15))
train_acc, test_acc, cv_acc = [], [], []
for d in depths:
    dt = DecisionTreeClassifier(max_depth=d, random_state=42)
    cv_acc.append(cross_val_score(dt, X_train, y_train, cv=5, scoring="accuracy").mean())
    dt.fit(X_train, y_train)
    train_acc.append(accuracy_score(y_train, dt.predict(X_train)))
    test_acc.append(accuracy_score(y_test, dt.predict(X_test)))

opt_depth = depths[int(np.argmax(cv_acc))]

fig, ax = plt.subplots()
ax.plot(depths, train_acc, "o-", color="#4E79A7", label="Train Accuracy")
ax.plot(depths, test_acc, "s-", color="#E15759", label="Test Accuracy")
ax.plot(depths, cv_acc, "^--", color="#59A14F", label="5-Fold CV Accuracy")
ax.axvline(opt_depth, color="#222222", linestyle=":", lw=1.5, label=f"Optimal Depth = {opt_depth}")
ax.set_xticks(depths)
ax.set_xlabel("Decision Tree max_depth")
ax.set_ylabel("Accuracy")
ax.set_title("P8 Step 3 — Train, Test & CV Accuracy Across Tree Depths")
ax.legend()
plt.tight_layout()
plt.show()

# Step 4 Plot: Underfit vs Optimal vs Overfit
regimes = [("Underfit (d=1)", 1), (f"Optimal (d={opt_depth})", opt_depth), ("Overfit (d=10)", 10)]
for lbl, d in regimes:
    print(f"{lbl:18s} | Train: {train_acc[d-1]:.4f} | Test: {test_acc[d-1]:.4f} | CV: {cv_acc[d-1]:.4f}")

x = np.arange(len(regimes))
w = 0.35
fig, ax = plt.subplots()
b1 = ax.bar(x - w / 2, [train_acc[d - 1] for _, d in regimes], w, label="Train Accuracy", color="#4E79A7")
b2 = ax.bar(x + w / 2, [test_acc[d - 1] for _, d in regimes], w, label="Test Accuracy", color="#F28E2B")
for b in list(b1) + list(b2):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"{b.get_height():.3f}", ha="center", fontsize=9, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels([lbl for lbl, _ in regimes])
ax.set_ylim(0.7, 1.02)
ax.set_ylabel("Accuracy")
ax.set_title("P8 Step 4 — Underfitting vs. Optimal Fit vs. Overfitting")
ax.legend()
plt.tight_layout()
plt.show()
