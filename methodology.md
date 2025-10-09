# README content
readme_text = """
# 🧠 Exam Score Prediction using Data Mining Techniques

**Author:** Piyush Choudhury  
**Roll No:** 16014223060

---

## 1. Problem Definition
- Analyze student exam performance using data mining and machine learning techniques.
- Predict final exam result (pass/fail or grade class) based on student performance indicators.
- Compare and evaluate three decision tree algorithms:
  - ID3
  - C4.5
  - Weighted C4.5

---

## 2. Literature Study
- Reproduces findings of the research paper *“Exam Score Analysis using Data Mining”* (Elsevier, 2023).
- Studied ID3 and C4.5 algorithms, including feature weighting for improved accuracy.
- Key evaluation metrics:
  - Accuracy
  - Precision
  - Recall
  - F1-score
  - ROC–AUC

---

## 3. Data Collection
- Original dataset: Chapter scores, practice questions, study time, final results.
- Extended dataset: `Marks_Final` from Kaggle for domain adaptability testing.

---

## 4. Data Preprocessing
- Handle missing values using imputation or removal.
- Encode categorical attributes (Label Encoding).
- Normalize or scale numerical features if required.
- Merge rare target classes for stable stratified train-test splits.
- Split dataset: 70% training, 30% testing.

---

## 5. Model Implementation

### a. ID3 Algorithm
- Implemented using `DecisionTreeClassifier` with `criterion='entropy'`.
- Trained and evaluated on preprocessed data.

### b. C4.5 Algorithm
- Added pruning and depth control (`max_depth`, `min_samples_split`).
- Trained and evaluated similarly.

### c. Weighted C4.5 Algorithm
- Feature importance calculated with `mutual_info_classif`.
- Features scaled according to importance.
- Trained weighted decision tree for improved performance.

---

## 6. Hyperparameter Tuning
- `GridSearchCV` used for tuning:
  - `max_depth`
  - `min_samples_split`
  - `min_samples_leaf`
  - `class_weight`
- Applied uniformly to all models for fair comparison.

---

## 7. Model Evaluation
- Metrics: Accuracy, Precision, Recall, F1-score, ROC–AUC.
- Visualizations: Confusion matrices, accuracy bar charts, ROC curves.

---

## 8. Result Analysis
- Weighted C4.5 showed ~+1.7% accuracy improvement over standard trees.
- Trend consistent with original research.

---

## 9. Extension to Marks_Final Dataset
- Applied preprocessing, training, and evaluation steps.
- Weighted C4.5 improved minority class predictions, demonstrating adaptability.

---

## ✅ Summary
- Feature weighting effective in decision tree classification.
- Results reproducible and extendable.
- Methodology adaptable to other domains like fraud detection.
"""

# Save as README.md
with open("README.md", "w", encoding="utf-8") as f:
    f.write(readme_text)

print("README.md file created successfully!")


