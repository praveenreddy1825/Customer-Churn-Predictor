# 📊 Customer Churn Predictor

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.0%2B-orange.svg?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-red.svg?logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io/)
[![Pandas](https://img.shields.io/badge/Pandas-2.0%2B-150458.svg?logo=pandas&logoColor=white)](https://pandas.pydata.org/)

An end-to-end Machine Learning pipeline designed to predict customer churn in the banking industry. By identifying high-risk customers likely to leave the bank, institutions can proactively deploy targeted retention strategies, reduce customer acquisition overhead, and enhance customer lifetime value (CLV).

---

## 📌 Table of Contents
- [Business Understanding](#-business-understanding)
- [Key Features](#-key-features)
- [Project Architecture](#-project-architecture)
- [Dataset Overview](#-dataset-overview)
- [Machine Learning Workflow](#-machine-learning-workflow)
- [Model Performance & Comparison](#-model-performance--comparison)
- [Installation & Setup](#-installation--setup)
- [Usage](#-usage)
- [Future Roadmap](#-future-roadmap)
- [Author](#-author)

---

## 🏢 Business Understanding

Customer churn occurs when a customer terminates their relationship with a service provider. In retail banking:
- **Acquiring a new customer** can cost 5 to 7 times more than retaining an existing one.
- **A 5% increase in customer retention** can increase profits by 25% to 95%.
- Early identification of dissatisfaction triggers (e.g., tenure stagnation, low product count, inactive account status) enables relationship managers to intervene before the customer switches banks.

This project delivers a clean, modular classification pipeline that benchmarks a linear baseline (**Logistic Regression**) against a gradient-boosted decision tree model (**XGBoost**) to score customer exit probabilities.

---

## ✨ Key Features

- **Modular Codebase**: Clean separation of concerns across data loading, preprocessing, model training, and visualization.
- **Leakage-Free Preprocessing**: Applies one-hot encoding (`pd.get_dummies(..., drop_first=True)`) on categorical attributes (`Geography`, `Gender`) and fits `StandardScaler` inside a scikit-learn `Pipeline` solely on training splits for Logistic Regression.
- **Multi-Model Benchmarking**: Trains and compares **Logistic Regression** (baseline) and **XGBoost (`XGBClassifier`)** on the same stratified 80/20 split (`random_state=42`).
- **Evaluation & Visual Diagnostics**: Computes Accuracy, ROC-AUC, full Classification Reports, Confusion Matrix heatmaps, and XGBoost Feature Importance charts.

---

## 📂 Project Architecture

```plaintext
Customer-Churn-Predictor/
│
├── data/
│   └── Churn_Modelling.csv     # 10,000-record banking customer dataset
│
├── src/
│   ├── __init__.py             # Module initialization
│   ├── data_loader.py          # Data ingestion utilities
│   ├── preprocessing.py        # Feature selection & one-hot encoding
│   ├── model.py                # Logistic Regression & XGBoost training/evaluation
│   └── visualize.py            # Confusion matrix & XGBoost feature importance plots
│
├── .gitignore                  # Git untracked files & cache exclusions
├── main.py                     # Project execution entrypoint (supports --no-plot)
├── req.txt                     # Dependency specifications
├── requirements.txt            # Dependency specifications (standardized)
└── README.md                   # Detailed project documentation
```

---

## 📋 Dataset Overview

The dataset (`data/Churn_Modelling.csv`) contains **10,000 records** and **14 attributes** describing customer demographics, account statuses, and bank engagement.

| Column Name | Type | Description | Role |
| :--- | :--- | :--- | :--- |
| `RowNumber` | Integer | Row index | Dropped (Identifier) |
| `CustomerId` | Integer | Unique customer identifier | Dropped (Identifier) |
| `Surname` | String | Customer last name | Dropped (Identifier) |
| `CreditScore` | Integer | Customer credit score | Feature |
| `Geography` | String | Country of residence (`France`, `Spain`, `Germany`) | One-Hot Encoded Feature |
| `Gender` | String | Customer gender (`Male`, `Female`) | One-Hot Encoded Feature |
| `Age` | Integer | Age in years | Feature |
| `Tenure` | Integer | Number of years the customer has been with the bank | Feature |
| `Balance` | Float | Account balance | Feature |
| `NumOfProducts` | Integer | Number of bank products the customer uses | Feature |
| `HasCrCard` | Binary | Customer possesses a credit card (1 = Yes, 0 = No) | Feature |
| `IsActiveMember` | Binary | Customer activity status (1 = Active, 0 = Inactive) | Feature |
| `EstimatedSalary` | Float | Estimated annual salary | Feature |
| `Exited` | Binary | Whether the customer churned (1 = Exited, 0 = Retained) | **Target Variable** |

---

## ⚙️ Machine Learning Workflow

```mermaid
flowchart LR
    A["Raw Dataset<br>(Churn_Modelling.csv)"] --> B["Data Loader<br>(load_data)"]
    B --> C["Preprocessing<br>(Drop IDs & One-Hot Encode)"]
    C --> D["Stratified Train/Test Split<br>(80% Train / 20% Test)"]
    D --> E1["Pipeline:<br>StandardScaler + Logistic Regression"]
    D --> E2["XGBoost Classifier<br>(n_estimators=200, max_depth=4)"]
    E1 --> F["Model Comparison<br>(Accuracy, ROC-AUC, F1)"]
    E2 --> F
    F --> G["Visualizations<br>(Confusion Matrix & Feature Importance)"]
```

1. **Ingestion (`src/data_loader.py`)**: Loads tabular CSV data into pandas DataFrames.
2. **Preprocessing (`src/preprocessing.py`)**:
   - Drops non-predictive identifier columns: `RowNumber`, `CustomerId`, `Surname`.
   - One-hot encodes nominal categorical features (`Geography`, `Gender`) with `drop_first=True`.
3. **Modeling (`src/model.py`)**:
   - Uses a stratified 80/20 train/test split (`stratify=y, random_state=42`) to preserve the ~20.4% churn class ratio.
   - Trains **Logistic Regression** inside a `Pipeline` with `StandardScaler`.
   - Trains **XGBoost (`XGBClassifier`)** with `n_estimators=200`, `max_depth=4`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`.
   - Automatically selects the top-performing model by **ROC-AUC**.
4. **Evaluation & Visualization (`src/visualize.py`)**:
   - Prints Accuracy, ROC-AUC, Confusion Matrix, and Classification Report for both models.
   - Plots the best model's Confusion Matrix heatmap and XGBoost's Top-10 Feature Importances.

---

## 📊 Model Performance & Comparison

Evaluating both models on the stratified 2,000-sample test set (`1,593` Retained, `407` Churned):

### Side-by-Side Comparison

| Model | Accuracy | ROC-AUC | Churn Precision (1) | Churn Recall (1) | Churn F1-Score (1) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** (Baseline) | 80.80% | 0.7748 | 0.59 | 0.19 | 0.28 |
| **XGBoost (`XGBClassifier`)** | **86.75%** | **0.8711** | **0.78** | **0.49** | **0.60** |

> **Key Takeaway**: Switching from linear Logistic Regression to gradient-boosted trees (**XGBoost**) increased **ROC-AUC from 0.7748 to 0.8711** (+0.0963), lifted overall accuracy to **86.75%**, and more than doubled minority-class **F1-score from 0.28 to 0.60**.

### XGBoost Classification Report
```plaintext
              precision    recall  f1-score   support

           0       0.88      0.96      0.92      1593
           1       0.78      0.49      0.60       407

    accuracy                           0.87      2000
   macro avg       0.83      0.73      0.76      2000
weighted avg       0.86      0.87      0.86      2000
```

### XGBoost Confusion Matrix
```plaintext
                Predicted Retained (0)   Predicted Churned (1)
Actual Retained (0)       1537                      56
Actual Churned (1)         209                     198
```

---

## 🚀 Installation & Setup

### Prerequisites
- Python 3.9 or higher
- Git

### 1. Clone the Repository
```bash
git clone https://github.com/praveenreddy1825/Customer-Churn-Predictor.git
cd Customer-Churn-Predictor
```

### 2. Create and Activate a Virtual Environment
- **On Windows:**
  ```powershell
  python -m venv venv
  venv\Scripts\activate
  ```
- **On macOS/Linux:**
  ```bash
  python3 -m venv venv
  source venv/bin/activate
  ```

### 3. Install Required Dependencies
```bash
pip install -r requirements.txt
```

---

## 💻 Usage

To run the full pipeline, compare Logistic Regression and XGBoost, and display the confusion matrix and feature importance plots:

```bash
python main.py
```

To run metrics evaluation in headless/terminal-only mode without opening plot windows:

```bash
python main.py --no-plot
```

### Programmatic Usage Example
```python
from src.data_loader import load_data
from src.preprocessing import preprocess
from src.model import train_and_evaluate
from src.visualize import plot_confusion_matrix, plot_feature_importance

# 1. Load data
data = load_data("data/Churn_Modelling.csv")

# 2. Preprocess features
X, y = preprocess(data)

# 3. Train & compare models
results, best_model_name = train_and_evaluate(X, y)
best_metrics = results[best_model_name]

print(f"Best Model: {best_model_name} (ROC-AUC: {best_metrics['roc_auc']:.4f})")
print("Classification Report:\n", best_metrics["classification_report"])

# 4. Visualize results
plot_confusion_matrix(best_metrics["confusion_matrix"], title=f"Confusion Matrix - {best_model_name}")
plot_feature_importance(results["XGBoost"]["model"], X.columns)
```

---

## 🔮 Future Roadmap

- [ ] **Address Class Imbalance**: Tune `scale_pos_weight` in XGBoost or apply SMOTE to further boost churn recall.
- [ ] **Hyperparameter Optimization**: Use Optuna or `RandomizedSearchCV` with cross-validation for XGBoost tuning.
- [ ] **Model Explainability**: Integrate SHAP (SHapley Additive exPlanations) for per-customer churn risk drivers.
- [ ] **Additional Ensembles**: Benchmark LightGBM and CatBoost alongside XGBoost.
- [ ] **Interactive Web App**: Build a live Streamlit or FastAPI dashboard for real-time customer churn scoring.
- [ ] **CI/CD & Testing**: Add `pytest` unit tests and GitHub Actions workflows.

---

## 👤 Author

**Praveen Reddy**
- GitHub: [@praveenreddy1825](https://github.com/praveenreddy1825)
- Repository: [Customer-Churn-Predictor](https://github.com/praveenreddy1825/Customer-Churn-Predictor)
