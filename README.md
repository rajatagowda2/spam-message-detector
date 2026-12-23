# Spam Message Detector

A machine learning web app that labels a text message as spam or not spam.
It started as a hands-on exercise in a Generative AI course (TF-IDF + Naive Bayes on 20 sample emails) and was extended with a real dataset and a Streamlit page.

## How it works

1. Load the messages and remove duplicates.
2. Split them into 80% training and 20% test data.
3. TF-IDF turns each message into numbers.
4. Multinomial Naive Bayes learns which words are common in spam.
5. The Streamlit page shows the label and spam probability.

## Results (1,035 test messages)

| Metric | Value |
|---|---|
| Accuracy | 98.2% |
| Spam precision | 96.7% |
| Spam recall | 88.5% |

Only about 13% of messages are spam, so precision and recall matter more than accuracy.

## Run it (Windows)

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python model.py
streamlit run app.py
```

## Limits

The data is SMS messages, so long emails may be labelled less accurately.

## Dataset

SMS Spam Collection by Tiago Almeida and Jose Maria Gomez Hidalgo, UCI Machine Learning Repository.
