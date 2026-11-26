# 📊 Customer Churn Predictor

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.0%2B-orange.svg?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-2.0%2B-150458.svg?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end Machine Learning pipeline designed to predict customer churn in the banking industry. By identifying high-risk customers likely to leave the bank, institutions can proactively deploy targeted retention strategies, reduce customer acquisition overhead, and enhance customer lifetime value (CLV).

---

## 📌 Table of Contents
- [Business Understanding](#-business-understanding)
- [Key Features](#-key-features)
- [Project Architecture](#-project-architecture)
- [Dataset Overview](#-dataset-overview)
- [Machine Learning Workflow](#-machine-learning-workflow)
- [Model Performance & Evaluation](#-model-performance--evaluation)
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

This project delivers a clean, modular classification pipeline to score customer exit probabilities based on demographic and banking history attributes.

---

## ✨ Key Features

- **Modular Codebase**: Clean separation of concerns across data loading, preprocessing, model training, and visualization.
- **Automated Data Preprocessing**: Handles categorical encoding (`Geography`, `Gender`) via `LabelEncoder` and standardizes numerical features using `StandardScaler`.
- **Baseline Classifier**: Employs Logistic Regression for clear interpretability and benchmark baseline performance.
- **Evaluation Suite**: Generates accuracy metrics, comprehensive classification reports (Precision, Recall, F1-Score), and annotated confusion matrix heatmaps.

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
│   ├── preprocessing.py        # Feature transformation, encoding & scaling
│   ├── model.py                # Model training, split & evaluation logic
│   └── visualize.py            # Confusion matrix & metric plots
│
├── .gitignore                  # Git untracked files & cache exclusions
├── main.py                     # Project execution entrypoint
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
| `Geography` | String | Country of residence (`France`, `Spain`, `Germany`) | Categorical Feature |
| `Gender` | String | Customer gender (`Male`, `Female`) | Categorical Feature |
| `Age` | Integer | Age in years | Feature |
| `Tenure` | Integer | Number of years the customer has been with the bank | Feature |
| `Balance` | Float | Account balance | Feature |
| `NumOfProducts`| Integer | Number of bank products the customer uses | Feature |
| `HasCrCard` | Binary | Customer possesses a credit card (1 = Yes, 0 = No) | Feature |
| `IsActiveMember`| Binary | Customer activity status (1 = Active, 0 = Inactive) | Feature |
| `EstimatedSalary`| Float | Estimated annual salary | Feature |
| `Exited` | Binary | Whether the customer churned (1 = Exited, 0 = Retained) | **Target Variable** |

---

## ⚙️ Machine Learning Workflow

```mermaid
flowchart LR
    A["Raw Dataset<br>(Churn_Modelling.csv)"] --> B["Data Loader<br>(load_data)"]
    B --> C["Preprocessing & Feature Engineering<br>(Drop IDs, LabelEncode, StandardScaler)"]
    C --> D["Train/Test Split<br>(80% Train / 20% Test)"]
    D --> E["Model Training<br>(Logistic Regression)"]
    E --> F["Evaluation & Metrics<br>(Accuracy, Precision, Recall, F1)"]
    F --> G["Visualization<br>(Confusion Matrix Heatmap)"]
```

1. **Ingestion (`src/data_loader.py`)**: Loads tabular CSV data into pandas DataFrames.
2. **Preprocessing (`src/preprocessing.py`)**:
   - Strips uninformative metadata: `RowNumber`, `CustomerId`, `Surname`.
   - Encodes categorical columns (`Geography`, `Gender`) into numerical format.
   - Normalizes feature scales via `StandardScaler` to prevent high-magnitude features (e.g., `Balance`, `EstimatedSalary`) from dominating gradient descent.
3. **Modeling (`src/model.py`)**:
   - Splits data using an 80/20 train/test partition (`random_state=42`).
   - Fits a `LogisticRegression` classifier.
4. **Evaluation & Visualization (`src/visualize.py`)**:
   - Computes accuracy, confusion matrix, and full classification report.
   - Plots an annotated Seaborn heatmap displaying True Negatives, False Positives, False Negatives, and True Positives.

---

## 📊 Model Performance & Evaluation

Evaluating the baseline Logistic Regression model on the 2,000-sample test set yields:

### Summary Metrics
| Metric | Value |
| :--- | :--- |
| **Overall Accuracy** | **81.55%** |
| **Precision (Retained - 0)** | 0.83 |
| **Recall (Retained - 0)** | 0.97 |
| **F1-Score (Retained - 0)** | 0.89 |
| **Precision (Churned - 1)** | 0.60 |
| **Recall (Churned - 1)** | 0.18 |
| **F1-Score (Churned - 1)** | 0.28 |

### Detailed Classification Report
```plaintext
              precision    recall  f1-score   support

           0       0.83      0.97      0.89      1607
           1       0.60      0.18      0.28       393

    accuracy                           0.82      2000
   macro avg       0.71      0.58      0.59      2000
weighted avg       0.78      0.82      0.77      2000
```

### Confusion Matrix
```plaintext
                Predicted Retained (0)   Predicted Churned (1)
Actual Retained (0)       1559                      48
Actual Churned (1)         321                      72
```

> **Analysis & Note on Imbalance**:  
> In banking churn datasets, the churned class is typically the minority (~20%). While the baseline model achieves ~81.5% accuracy, recall on the churned class can be significantly improved using class weighting (`class_weight='balanced'`), oversampling techniques like SMOTE, and non-linear ensemble algorithms (e.g., Random Forest, XGBoost).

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

To run the full data pipeline, train the model, output evaluation metrics, and display the confusion matrix:

```bash
python main.py
```

### Programmatic Usage Example
```python
from src.data_loader import load_data
from src.preprocessing import preprocess
from src.model import train_and_evaluate
from src.visualize import plot_confusion_matrix

# 1. Load data
data = load_data("data/Churn_Modelling.csv")

# 2. Preprocess & scale features
X, y = preprocess(data)

# 3. Train model & evaluate
model, acc, cm, cr = train_and_evaluate(X, y)

print(f"Model Accuracy: {acc * 100:.2f}%")
print("Classification Report:\n", cr)

# 4. Visualize results
plot_confusion_matrix(cm)
```

---

## 🔮 Future Roadmap

- [ ] **Address Class Imbalance**: Incorporate SMOTE (Synthetic Minority Over-sampling Technique) and cost-sensitive learning.
- [ ] **Ensemble Models**: Benchmark advanced classifiers including Random Forest, LightGBM, CatBoost, and XGBoost.
- [ ] **Hyperparameter Optimization**: Implement Bayesian optimization or Optuna for automated tuning.
- [ ] **Feature Importance**: Analyze feature impact using SHAP (SHapley Additive exPlanations) values.
- [ ] **Interactive Web App**: Build a live dashboard interface using Streamlit or FastAPI for real-time customer churn risk scoring.
- [ ] **CI/CD & Dockerization**: Package the project as a containerized microservice with automated testing workflows.

---

## 👤 Author

**Praveen Reddy**
- GitHub: [@praveenreddy1825](https://github.com/praveenreddy1825)
- Repository: [Customer-Churn-Predictor](https://github.com/praveenreddy1825/Customer-Churn-Predictor)

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
