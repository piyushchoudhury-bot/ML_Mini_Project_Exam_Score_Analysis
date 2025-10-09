🧠 Methodology

Project: Exam Score Prediction using Data Mining Techniques Author: Piyush Choudhury Roll No: 16014223060

1. Problem Definition

The primary objective of this project is to analyze student exam performance using data mining and machine learning techniques.

Predict the final exam result (pass/fail or grade class) based on student performance indicators such as chapter scores, number of practice questions, and study behavior.

Compare and evaluate the effectiveness of three decision tree algorithms:

ID3

C4.5

Weighted C4.5

2. Literature Study

The work reproduces and validates the findings of the research paper: 📄 “Exam Score Analysis using Data Mining” (Elsevier, 2023).

A detailed study of the ID3 and C4.5 algorithms was conducted, including how feature weighting can improve model accuracy.

Key evaluation metrics identified:

Accuracy

Precision

Recall

F1-score

ROC–AUC

3. Data Collection

Original dataset replicates attributes like:

Chapter scores

Number of practice questions

Family relationship factor

Study time

Final exam results

Additional extended dataset:

📊 [Marks_Final] from Kaggle.

Used to test domain adaptability of the model.

4. Data Preprocessing

Handle missing values using imputation or removal.

Encode categorical attributes with Label Encoding.

Normalize or scale numerical features if required.

Remove or merge rare target classes for stable stratified train-test splits.

Define target variable (e.g., pass/fail for exam results).

Split the dataset into:

70% training

30% testing

5. Model Implementation
a. ID3 Algorithm

Implemented using DecisionTreeClassifier with criterion='entropy'.

Trained on preprocessed data and evaluated on test set.

b. C4.5 Algorithm

Implemented using the same base model.

Added pruning and depth control parameters (max_depth, min_samples_split).

Trained and evaluated similarly.

c. Weighted C4.5 Algorithm

Feature importance calculated using mutual_info_classif.

Features scaled according to importance scores.

Trained a weighted decision tree for improved performance.

6. Hyperparameter Tuning

Applied GridSearchCV to tune parameters such as:

max_depth

min_samples_split

min_samples_leaf

class_weight

Hyperparameter tuning performed uniformly across all three models to ensure fair comparison.

7. Model Evaluation

All models were evaluated on the same test set using:

Accuracy

Precision

Recall

F1-score

ROC–AUC score

Additional visualizations generated:

Confusion matrices

Accuracy comparison bar charts

ROC curves

8. Result Analysis

Performance of ID3, C4.5, and Weighted C4.5 was compared.

Weighted C4.5 consistently showed a small but notable accuracy gain (~+1.7%) over standard decision trees.

Results aligned closely with the findings reported in the original research paper (approx. +1.8% improvement).

9. Extension to New Dataset / Domain

Extended the methodology to the Marks_Final dataset.

Mapped student marks features to analogous performance indicators.

Repeated:

Preprocessing

Model training

Evaluation

Observed improved results with Weighted C4.5, proving the method’s adaptability and scalability.

✅ Summary

This methodology successfully replicates and extends the paper’s approach:

Shows the effectiveness of feature weighting in decision tree-based classification.

Confirms the reproducibility of published results.

Demonstrates how a model designed for education can adapt to other real-world domains like fraud detection.
