# Spam Message Detector

A machine learning app that classifies SMS messages as spam or not spam.
Built with Python, scikit-learn and Streamlit.

**Live demo:** [add link after deployment]

![App screenshot](screenshot.png)

## Problem
Spam messages waste time and can be harmful (scams, phishing). This project
trains a model to detect them automatically from the message text.

## Dataset
SMS Spam Collection (Kaggle / UCI): 5,572 messages, about 13% spam.
Because spam is rare, accuracy alone is misleading, so I also evaluate
precision and recall.

## Approach
1. Split the data 80/20 into training and test sets (stratified)
2. Convert text to numbers with TF-IDF (7,440 words)
3. Train and compare three models
4. Save the best model with joblib and serve it with Streamlit

## Results (test set, 1,115 messages)

| Model | False alarms | Spam missed | Spam precision | Spam recall | Spam F1 |
|---|---|---|---|---|---|
| Naive Bayes | 0 | 35 | 1.00 | 0.77 | 0.87 |
| Logistic Regression | 0 | 36 | 1.00 | 0.76 | 0.86 |
| Logistic Regression (balanced) | 8 | 12 | 0.94 | 0.92 | 0.93 |

The first two models never flagged a real message, but let about a quarter
of spam through. Using `class_weight="balanced"` caught 24 more spam
messages at the cost of 8 false alarms. I chose it as the final model.

## Limitations
- Trained on older English SMS data, so modern scams may be missed
- Only uses word frequency, not context or sender information
- [add 1 failure case you found, if any]

## How to run
pip install -r requirements.txt
streamlit run app.py

## Files
- spam_detector.ipynb: data exploration, training and evaluation
- app.py: Streamlit web app
- spam_model.pkl, vectorizer.pkl: saved model and vectorizer