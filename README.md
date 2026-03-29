# EV Adoption Behavior in India 🚗⚡

## 📌 Project Overview
This project analyzes factors influencing electric vehicle (EV) adoption in India using a simulated dataset. The goal is to understand how demographic and behavioral variables impact the likelihood of EV adoption.

---

## 🎯 Objectives
- Analyze key factors affecting EV adoption
- Build a predictive model using Logistic Regression
- Evaluate model performance using classification metrics
- Derive meaningful insights from the results

---

## 🛠️ Tools & Technologies
- Python
- Pandas
- Scikit-learn
- Matplotlib

---

## 📊 Dataset
- Simulated dataset (n = 100)
- Features include:
  - Age
  - Income
  - Education
  - Gender
  - Region
  - EV Awareness
  - Cost Concern
- Target variable:
  - EV Adoption (0 = No, 1 = Yes)

---

## 🔧 Methodology

### 1. Data Cleaning
- Handled missing values using 'unknown'
- Standardized categorical values (lowercase)

### 2. Encoding
- Binary Encoding → EV Awareness
- Ordinal Encoding → Age, Income, Education, Cost Concern
- One-Hot Encoding → Gender, Region

### 3. Model Building
- Logistic Regression model trained on 80% of data
- Tested on 20% unseen data

---
## 📈 Results

- Accuracy: **75%**

- Confusion Matrix:
         Predicted
        0      1


- Recall (EV adopters): **0.67**

## 🔍 Key Insights

- EV awareness is a strong positive predictor of adoption
- Income level influences adoption likelihood
- Model performs better in predicting non-adopters than adopters
- Some adopters are missed (false negatives), indicating scope for improvement

---

## ⚠️ Limitations
- Small dataset size (n=100)
- Slight class imbalance
- Simulated data may not reflect real-world complexity

---

## 🚀 Future Improvements
- Use larger and real-world datasets
- Try advanced models (Random Forest, XGBoost)
- Improve recall using resampling techniques

---

## 👩‍💻 Author
**Mathuvanthi Villenthi**