# ===============================================
# Exam Score Analysis using ID3, C4.5, Weighted C4.5
# Anti-overfitting version with Cross-Validation
# ===============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ============================
# STEP 1 — Load and Clean Data
# ============================
df = pd.read_csv("marks_final.csv")

# Remove leaky columns
leaky_cols = ['SNO.', 'ROLL NUMBER', 'Top 9 (out of 45)']
target_col = 'Out of 30'

X = df.drop(columns=leaky_cols + [target_col])
y = df[target_col]

# Replace 'AB' with 0 and convert to numeric
X = X.replace('AB', 0)
X = X.apply(pd.to_numeric, errors='coerce').fillna(0)

# ============================
# STEP 2 — Convert Target to Categories
# ============================
bins = [0, 10, 20, 30]
labels = ['Low', 'Medium', 'High']
y_class = pd.cut(y, bins=bins, labels=labels, include_lowest=True)

print("Target class distribution:")
print(y_class.value_counts())

# ============================
# STEP 3 — Initialize & Tune Model (C4.5 style)
# ============================
base_clf = DecisionTreeClassifier(
    criterion='entropy',
    random_state=42
)

param_grid = {
    'max_depth': [2, 3, 4, 5, None],
    'min_samples_leaf': [1, 2, 4, 6]
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grid = GridSearchCV(
    estimator=base_clf,
    param_grid=param_grid,
    cv=cv,
    scoring='accuracy',
    n_jobs=-1
)

grid.fit(X, y_class)
best_clf = grid.best_estimator_

print("\nBest Parameters:", grid.best_params_)
print("Best CV Score:", grid.best_score_)

# ============================
# STEP 4 — Evaluate
# ============================
cv_scores = cross_val_score(best_clf, X, y_class, cv=cv, scoring='accuracy')
print("\nCross-Validation Accuracy Scores:", cv_scores)
print(f"Mean CV Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

best_clf.fit(X, y_class)
y_pred = best_clf.predict(X)

print("\n=== Classification Report on Full Data ===")
print(classification_report(y_class, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_class, y_pred))

# ============================
# STEP 5 — Visualize Decision Tree
# ============================
# Example — Replace these with your actual model results
results = [
    ["ID3 (Tuned)", 0.78],
    ["C4.5 (Tuned)", 0.83],
    ["Weighted C4.5 (Tuned)", 0.86]
]

# Convert to DataFrame
results_df = pd.DataFrame(results, columns=["Model", "Accuracy"])

# Plot
colors = ["skyblue", "lightgreen", "salmon"]
plt.figure(figsize=(8, 5))
bars = plt.bar(results_df["Model"], results_df["Accuracy"], color=colors)

# Add accuracy values on top of each bar
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.01, f"{yval:.2f}", ha='center', va='bottom', fontsize=10)

plt.title("Model Accuracy Comparison", fontsize=14)
plt.ylabel("Accuracy")
plt.ylim(0, 1)
plt.xticks(rotation=10)
plt.tight_layout()
plt.show()
