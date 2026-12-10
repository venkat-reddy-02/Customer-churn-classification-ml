# Bank Customer Churn Prediction

A machine learning classification project that predicts whether a bank customer will leave the bank (`Exited`) based on demographic, account, and behavioral features. The workflow compares **Logistic Regression** and **Decision Tree** classifiers using `scikit-learn`.

---

## 📊 Dataset Overview

The dataset contains **165,034 records** (164,480 after deduplication) across customer banking attributes:

* **Features Used (8):**
  * `CreditScore`: Customer's credit score
  * `Age`: Customer's age in years
  * `Tenure`: Number of years the customer has been with the bank
  * `Balance`: Account balance
  * `NumOfProducts`: Number of bank products utilized
  * `HasCrCard`: Whether the customer holds a credit card (`1` = Yes, `0` = No)
  * `IsActiveMember`: Active membership status (`1` = Active, `0` = Inactive)
  * `EstimatedSalary`: Estimated annual salary
* **Dropped Columns:** `id`, `CustomerId`, `Surname` (identifiers), `Geography`, `Gender`
* **Target Variable:** `Exited` (`1` = Churned, `0` = Retained)

---

## ⚙️ Methodology & Workflow

1. **Data Cleaning:** Inspected missing values (`0` nulls found) and removed `554` duplicate rows.
2. **Train-Test Split:** Split the dataset into **70% training** (`115,136` rows) and **30% testing** (`49,344` rows) with `random_state=23`.
3. **Model Training & Validation:**
   * **Logistic Regression** (`solver='liblinear'`, evaluated with 5-fold cross-validation).
   * **Decision Tree Classifier** (`max_depth=5`).

---

## 📈 Model Performance

| Model | Test Accuracy | Precision (Churn) | Recall (Churn) | F1-Score (Churn) |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 78.66% | 0.12 | 0.49 | 0.19 |
| **Decision Tree (`max_depth=5`)** | **85.80%** | **0.50** | **0.75** | **0.60** |

* **Key Takeaway:** The Decision Tree classifier significantly outperformed Logistic Regression on this dataset, achieving **85.80% accuracy** and capturing **75% of churned customers** (compared to 49% for Logistic Regression), largely driven by non-linear splits on `Age` and `IsActiveMember`.

---

## 🛠️ Tech Stack

* **Language:** Python
* **Libraries:** `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`

---

## 🚀 How to Run

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/bank-customer-churn-prediction.git
   cd bank-customer-churn-prediction
