# SMS Spam Detector using NLP and Machine Learning

An end-to-end machine learning project that classifies SMS messages as **spam** or **ham** using text preprocessing, TF-IDF vectorization, model comparison, cross-validation, explainability, and a Streamlit web app.

## Resume Description

Developed an end-to-end SMS spam detection system using NLP and machine learning, applying text preprocessing, TF-IDF vectorization, and comparative model training across Naive Bayes, Logistic Regression, and Linear SVM.

Evaluated model performance using 5-fold cross-validation with spam F1-score, then deployed the best-performing model in a Streamlit app for real-time spam classification with confidence scoring and top-word explanations.

## What You Will Learn

- Python basics
- Pandas for loading datasets
- Text preprocessing
- NLP basics
- TF-IDF vectorization
- Train/test split
- Classification models
- Accuracy, precision, recall, and F1-score
- Cross-validation
- Model explainability
- Saving models with Joblib
- Building a simple Streamlit app

## Project Structure

```text
sms-spam-detector/
|-- app.py
|-- download_dataset.py
|-- train_model.py
|-- requirements.txt
|-- README.md
|-- data/
|   |-- SMSSpamCollection
|   `-- custom_examples.csv
|-- models/
|   |-- spam_detector_pipeline.joblib
|   |-- model_report.txt
|   `-- top_features.txt
`-- src/
    `-- text_utils.py
```

## How It Works

1. Load the SMS Spam Collection dataset.
2. Clean each message by lowercasing text, replacing links/numbers, removing punctuation, and fixing spacing.
3. Convert text into numeric features using TF-IDF.
4. Train multiple classification models.
5. Compare models using 5-fold cross-validation and spam F1-score.
6. Save the best trained pipeline.
7. Save top spam/ham words and phrases for model explainability.
8. Use Streamlit for real-time predictions with confidence and explanation.

## Setup

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download the dataset:

```bash
python download_dataset.py
```

Train the models:

```bash
python train_model.py
```

Run the web app:

```bash
streamlit run app.py
```

## Dataset

This project uses the public **SMS Spam Collection** dataset from the UCI Machine Learning Repository.

The dataset contains labeled SMS messages:

- `ham`: normal message
- `spam`: unwanted promotional/fraudulent message

## Models Compared

- Multinomial Naive Bayes
- Logistic Regression
- Linear SVM

## Explainability

The training script saves the most important spam-like and ham-like words/phrases to:

```text
models/top_features.txt
```

The app also shows the top words from the user's message that contributed most to the prediction. This helps answer the interview question: **"Why did the model classify this message as spam?"**

## Interview Explanation

I built a text classification system that detects whether an SMS message is spam or not. I cleaned the text data, converted messages into TF-IDF numerical features, trained multiple machine learning classifiers, compared them using 5-fold cross-validation and spam F1-score, saved the best model, and deployed it with Streamlit for real-time predictions. I also added explainability by showing the top words and phrases most responsible for each prediction.

## Future Improvements

- Add charts for model comparison
- Add more advanced preprocessing
- Deploy online using Streamlit Community Cloud
- Add a larger multilingual spam dataset
- Add more advanced explainability using SHAP or LIME
