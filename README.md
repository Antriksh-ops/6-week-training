# 📖 6-Week Industrial Training Diary

## 👋 Introduction

Welcome to my six-week industrial training diary.

This repository documents my learning, progress, challenges and achievements while developing **Student Performance Prediction Using Machine Learning** during industrial training at **Novem Controls Pvt. Ltd., Mohali**.

The project estimates a student's performance category and final marks from seven factors: attendance, daily study hours, previous marks, assignment score, sleep hours, class participation and parental support. It covers synthetic data generation, data validation, exploratory data analysis, preprocessing, classification, regression, model comparison, hyperparameter tuning, evaluation, a Streamlit interface, testing and documentation.

The dataset contains **1,200 synthetic records** and no real student records or personally identifiable information.

## 🎓 Project Overview

The system produces two outputs:

1. **Performance category:** At-Risk, Average or High.
2. **Estimated final marks:** a numeric estimate out of 100.

This is an educational decision-support prototype, not an automatic grading system. Predictions are estimates and must not be the sole basis for grading or other high-stakes decisions. Results on synthetic data must be revalidated using real, consent-based data before practical use.

## 📅 Daily Diary

| Week | Day | Topics Covered |
| --- | --- | --- |
| Week 1 | Day 1 (23 June 2026) | Training Introduction and Project Understanding |
| Week 1 | Day 2 (24 June 2026) | Requirement Analysis and Feature Identification |
| Week 1 | Day 3 (25 June 2026) | Development Environment and Technology Setup |
| Week 1 | Day 4 (26 June 2026) | Project Architecture and Module Planning |
| Week 1 | Day 5 (29 June 2026) | Synthetic Dataset Design |
| Week 2 | Day 6 (30 June 2026) | Implementing Dataset Generation |
| Week 2 | Day 7 (1 July 2026) | Data Loading and Validation with pandas |
| Week 2 | Day 8 (2 July 2026) | Exploratory Data Analysis – Descriptive Statistics |
| Week 2 | Day 9 (3 July 2026) | Visualising Feature and Category Distributions |
| Week 2 | Day 10 (6 July 2026) | Correlation Analysis and Feature Relationships |
| Week 3 | Day 11 (7 July 2026) | Preparing Features and Target Labels |
| Week 3 | Day 12 (8 July 2026) | Train-Test Split and Data Leakage Prevention |
| Week 3 | Day 13 (9 July 2026) | Feature Scaling with StandardScaler |
| Week 3 | Day 14 (10 July 2026) | Training Baseline Classification Algorithms |
| Week 3 | Day 15 (13 July 2026) | Cross-Validation and Classification Metrics |
| Week 4 | Day 16 (14 July 2026) | Comparing Baseline Classifiers |
| Week 4 | Day 17 (15 July 2026) | Understanding Regression for Marks Estimation |
| Week 4 | Day 18 (16 July 2026) | Training and Evaluating Regression Models |
| Week 4 | Day 19 (17 July 2026) | Hyperparameter Tuning with GridSearchCV |
| Week 4 | Day 20 (20 July 2026) | Selecting the Final Classification Model |
| Week 5 | Day 21 (21 July 2026) | Detailed Evaluation of the Final Classifier |
| Week 5 | Day 22 (22 July 2026) | ROC-AUC and Probability Analysis |
| Week 5 | Day 23 (23 July 2026) | Feature Importance and Interpretation |
| Week 5 | Day 24 (24 July 2026) | Saving Models and Building the Prediction Module |
| Week 5 | Day 25 (27 July 2026) | Developing the Streamlit User Interface |
| Week 6 | Day 26 (28 July 2026) | Displaying Results and Responsible-Use Messages |
| Week 6 | Day 27 (29 July 2026) | Functional Testing with Student Profiles |
| Week 6 | Day 28 (30 July 2026) | Boundary and Input Validation Testing |
| Week 6 | Day 29 (31 July 2026) | Reproducibility and Full Pipeline Testing |
| Week 6 | Day 30 (3 August 2026) | Defect Review, Maintenance and Future Improvements |

---

## 📌 Repository Structure

```text
Student-Performance-Prediction-6-Week-Diary/
├── README.md
├── WEEKLY-SUMMARY.md
├── GITHUB-GUIDE.md
├── Week-1/
│   ├── Day-1.md ... Day-5.md
├── Week-2/
│   ├── Day-6.md ... Day-10.md
├── Week-3/
│   ├── Day-11.md ... Day-15.md
├── Week-4/
│   ├── Day-16.md ... Day-20.md
├── Week-5/
│   ├── Day-21.md ... Day-25.md
└── Week-6/
    ├── Day-26.md ... Day-30.md
```

## 🎯 My Goal

Each daily entry records:
- 📚 What I learned
- 💻 Tasks completed
- ⚠️ Challenges faced
- ✅ How I approached them
- 💡 Key takeaways
- 📦 Work output

## 🚀 Technologies and Tools

**Programming and data:** Python, NumPy, pandas

**Machine learning:** scikit-learn, Logistic Regression, KNN, Gaussian Naive Bayes, Decision Tree, SVM, Random Forest, Gradient Boosting, Linear Regression and regression ensembles

**Visualisation and interface:** Matplotlib, Seaborn, Streamlit

**Model persistence and development:** Joblib, Git, GitHub, VS Code

## 🧠 Project Workflow

1. Generate a privacy-safe synthetic dataset.
2. Validate records and perform exploratory analysis.
3. Split data into training and held-out test sets using stratification.
4. Standardise features inside scikit-learn pipelines.
5. Train and compare classification and regression algorithms.
6. Use stratified five-fold cross-validation and GridSearchCV.
7. Evaluate final models on unseen test data.
8. Save trained models and evaluation results.
9. Return category, class probabilities and estimated marks from the prediction module.
10. Present predictions through Streamlit and test the application.

## 📊 Results Recorded in the Report

- Dataset: 1,200 synthetic records.
- Training set: 960 records (80%); test set: 240 records (20%).
- Selected classifier: Logistic Regression, C = 10.
- Classification test accuracy: 81.67%; weighted F1: 0.816.
- Selected regression model: Linear Regression.
- Regression MAE: 3.83; RMSE: 4.71; R²: 0.848.

These results describe model behaviour on the synthetic dataset only; they are not evidence of performance on real students.

## 🌱 Final Reflection

During this training, I gained experience with the end-to-end machine-learning workflow: problem definition, data preparation, EDA, preprocessing, model comparison, tuning, evaluation and application development. I also learned the importance of reproducibility, input validation, privacy, interpretability and responsible communication of predictions.

## ⭐ "Consistent learning and careful experimentation turn ideas into working solutions."

Thank you for visiting my training diary!
