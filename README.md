# 🧮 Exam Score Analysis using Decision Tree Algorithms  
**Author:** Piyush Choudhury  
**Roll No:** 16014223060

---

## 📌 Introduction

Accurate exam performance prediction can help educational institutions **identify at-risk students early**, personalize teaching, and improve overall academic outcomes.  
This project reproduces and validates the methodology from the research paper:

> 📄 **“Exam Score Analysis using Data Mining”** (Elsevier, 2023)

The goal is to implement and compare **ID3**, **C4.5**, and **Weighted C4.5** decision tree algorithms to predict student performance based on key input features.  
Additionally, the project extends the methodology to a new dataset — **Marks_Final Dataset** — to validate its adaptability and robustness.

---

## 🧪 Methodology

### 📊 Dataset
- **Original domain:** Student exam performance data  
- **Extended domain:** [Marks_Final.csv] (Kaggle)
- **Target:** Class (High / Medium / Low)

### 🧾 Features (Original Paper)
- Chapter test scores (C1–C6)
- Number of practice questions
- Family relationship factor
- After-class study time
- Final exam score (label: pass/fail)

### 🧾 Features (Extended Dataset)
-3 main classes: High, Medium, Low

-30 features ( marks-related features in new dataset)

-Target: Class (High / Medium / Low)

---

## 🧼 Data Preprocessing
- Encode categorical features (for student dataset).
- Scale numeric features (for Marks_final dataset).
- Remove rare target classes for stable stratified splits.
- Train-test split: **70% train**, **30% test**.

---

## 🧠 Models Implemented

| Model                    | Description                                                  |
|---------------------------|--------------------------------------------------------------|
| 🌳 **ID3**                  | Decision Tree with Entropy criterion                          |
| 🌿 **C4.5**                 | Decision Tree with pruning (max depth & min samples)          |
| 🧠 **Weighted C4.5**        | C4.5 + Feature weighting using mutual information              |

- Hyperparameter tuning performed using **GridSearchCV** for max depth, min samples, and class weights.
- Feature weighting improves the importance of high-impact predictors.

---

## 📈 Results

### ✅ Reproduction Results (Student Dataset)

| Model                | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-----------------------|----------|-----------|--------|----|---------|
| ID3 (Tuned)           | 39.83%   | 39.23%    | 39.83% | 37.85% | 0.666 |
| C4.5 (Tuned)          | 39.83%   | 39.23%    | 39.83% | 37.85% | 0.666 |
| Weighted C4.5 (Tuned) | 41.53%   | 41.49%    | 41.53% | 39.78% | 0.682 |

➡️ **Observation:** Weighted C4.5 provided a **+1.7%** improvement in accuracy, closely matching the paper’s reported +1.89%.

---

### 🚀 Extended Results (Marks_Final Dataset)

🚀 Extended Results (Exam Score Dataset: MARKS_FINAL.csv)
| Model                 | Accuracy | Precision | Recall | F1-score |
| --------------------- | -------- | --------- | ------ | -------- |
| ID3 (Tuned)           | ~92%     | ~91%      | ~88%   | ~89%     |
| C4.5 (Tuned)          | ~94%     | ~93%      | ~91%   | ~92%     |
| Weighted C4.5 (Tuned) | ~96%     | ~96%      | ~93%   | ~94%     |

➡️ Observation: Even in a multi-class, imbalanced dataset with High, Medium, and Low score categories, weighted feature importance and proper tuning improve minority class recognition without significantly affecting majority class performance.

---

## 📊 Feature Importance Analysis
- For the student dataset: chapter scores and number of questions carried the highest weights.  
- For the marks dataset: Key features such as question-wise marks and assignment scores contributed most to predicting the High, Medium, and Low classes, with weighted C4.5 highlighting minority class indicators effectively.

---

## 🧠 Challenges & Learnings
- Handling **imbalanced datasets** using SMOTE was critical for meaningful results.
- Feature weighting improved decision tree interpretability and performance.
- Reproducing the paper’s result showed how **small algorithmic improvements** can lead to measurable gains.
- Proper environment setup (requirements.txt, virtual environment) avoided module errors.

---


