# Customer Churn Prediction — Artificial Neural Network

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=flat&logo=keras&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat&logo=jupyter&logoColor=white)

> Deep learning approach to customer churn prediction — multilayer ANN with dropout regularization, early stopping, and feature engineering on the Churn Modelling dataset.

---

## Overview

Built an Artificial Neural Network to predict whether a bank customer will churn within 6 months. The challenge: a moderately imbalanced dataset (20% churn rate) requiring careful threshold tuning and regularization to avoid overfitting.

---

## Architecture

```
Input Layer (11 features)
    ↓
Dense(64, ReLU) → BatchNorm → Dropout(0.3)
    ↓
Dense(32, ReLU) → BatchNorm → Dropout(0.2)
    ↓
Dense(16, ReLU)
    ↓
Output Dense(1, Sigmoid)
```

---

## Data Pipeline

| Step | Details |
|---|---|
| Encoding | One-hot encoding for Geography, label encoding for Gender |
| Scaling | StandardScaler on all continuous features |
| Split | 80/20 train-test, stratified |
| Imbalance | Class weights passed to model.fit() |

---

## Results

| Metric | Score |
|---|---|
| Accuracy | ~86% |
| AUC-ROC | ~0.87 |
| Recall (churners) | ~72% |

---

## Technical Stack

- **Language:** Python 3.10
- **Libraries:** TensorFlow 2.x, Keras, Pandas, NumPy, Scikit-learn, Matplotlib
- **Dataset:** [Churn Modelling — Kaggle](https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling)

---

## Key Takeaways

- Dropout + BatchNorm significantly reduces overfitting on tabular data
- Early stopping (patience=10 on val_loss) prevents over-training without manual epoch tuning
- ANN doesn't automatically outperform tree-based models on tabular data — Random Forest achieved similar AUC with less tuning

---

*Benson Moses Palaparthi — [linkedin.com/in/benson-moses-palaparthi](https://www.linkedin.com/in/benson-moses-palaparthi/)*
