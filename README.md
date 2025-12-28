# Credit Card Fraud Detection

## Overview

This is an **end-to-end machine learning project** for detecting fraudulent credit card transactions.

The project demonstrates a **realistic ML workflow**:

* Data loading and preprocessing
* Handling class imbalance using **SMOTE**
* Training a **Logistic Regression** model
* Evaluation using **ROC-AUC**
* Saving trained model artifacts
* Serving predictions via a **FastAPI REST API**

## Project Structure

```
fraud-detection/
│
├── api/
│   └── app.py              # FastAPI inference server
│
├── data/
│   └── creditcard.csv      # Dataset (ignored in Git)
│
├── model/
│   ├── fraud_model.pkl     # Trained model (ignored in Git)
│   └── scaler.pkl          # Scaler (ignored in Git)
│
├── notebooks/
│   └── eda.ipynb           # Exploratory data analysis
│
├── src/
│   ├── train.py            # Training pipeline
│   └── predict.py          # Local prediction script
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Dataset

* **Source**: Kaggle – Credit Card Fraud Detection
  [https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
* **Transactions**: 284,807
* **Fraud rate**: ~0.17% (highly imbalanced)
* **Features**:

  * `V1`–`V28` (PCA-transformed)
  * `Time`
  * `Amount`
* **Target**:

  * `Class` → `0` = Non-fraud, `1` = Fraud

**Note**:
The dataset is listed in `.gitignore` and is **not included** in the repository.
Download it manually and place it inside the `data/` directory.

## Tech Stack

* Python
* NumPy, Pandas
* Scikit-learn
* Imbalanced-learn (SMOTE)
* FastAPI
* Uvicorn
* Joblib

## Setup Instructions

### 1. Clone the repository

```bash
git clone https://github.com/giddamansoorbasha/fraud-detection.git
cd fraud-detection
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate:

```bash
# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Model Training

Run the training script:

```bash
python src/train.py
```

### Training steps:

* Loads the dataset
* Scales only the `Amount` feature
* Applies **SMOTE** on training data only
* Trains a **Logistic Regression** model
* Evaluates using **ROC-AUC**
* Saves:

  * `model/fraud_model.pkl`
  * `model/scaler.pkl`

ROC-AUC score is printed during training.

## Running the API

Start the FastAPI server:

```bash
uvicorn api.app:app --reload
```

* Server runs at: `http://127.0.0.1:8000`
* Endpoint: `POST /predict`

## API Usage

### Request Format (JSON)

```json
{
  "Time": 0,
  "V1": -1.359807,
  "V2": -0.072781,
  "V3": 2.536347,
  "V4": 1.378155,
  "V5": -0.338321,
  "V6": 0.462388,
  "V7": 0.239599,
  "V8": 0.098698,
  "V9": 0.363787,
  "V10": 0.090794,
  "V11": -0.551600,
  "V12": -0.617801,
  "V13": -0.991390,
  "V14": -0.311169,
  "V15": 1.468177,
  "V16": -0.470401,
  "V17": 0.207971,
  "V18": 0.025791,
  "V19": 0.403993,
  "V20": 0.251412,
  "V21": -0.018307,
  "V22": 0.277838,
  "V23": -0.110474,
  "V24": 0.066928,
  "V25": 0.128539,
  "V26": -0.189115,
  "V27": 0.133558,
  "V28": -0.021053,
  "Amount": 149.62
}
```

### Response Format (JSON)

```json
{
  "fraud_probability": 0.0123,
  "is_fraud": false
}
```

## Model Evaluation

* **Metric used**: ROC-AUC
* Evaluated on unseen test data
* ROC-AUC is preferred due to extreme class imbalance

## Design Decisions

* Scaled only `Amount` (PCA features already normalized)
* SMOTE applied only on training data to avoid leakage
* Raw data and model artifacts excluded from Git
* Clear separation between training, inference, and API layers

## Author

**Gidda Mansoor Basha**
LinkedIn: [https://www.linkedin.com/in/giddamansoorbasha/](https://www.linkedin.com/in/giddamansoorbasha/)