# Spam detection with TF-IDF + Multinomial Naive Bayes
import csv
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB


def train():
    # 1. Load the dataset and drop repeated messages, so that the same
    #    message cannot be in both the training and the test data
    data = pd.read_csv("spam.tsv", sep="\t", names=["label", "message"],
                       quoting=csv.QUOTE_NONE)
    data = data.drop_duplicates()

    # 2. Keep 20% of the messages aside for testing
    X_train, X_test, y_train, y_test = train_test_split(
        data["message"], data["label"],
        test_size=0.2, random_state=42, stratify=data["label"])

    # 3. Turn text into numbers. Learn the words from training data only
    vectorizer = TfidfVectorizer()
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # 4. Train. alpha is smoothing, for words not seen in a class
    model = MultinomialNB(alpha=0.1)
    model.fit(X_train_tfidf, y_train)

    return vectorizer, model, y_test, model.predict(X_test_tfidf)


def predict(vectorizer, model, message):
    """Return (label, probability that the message is spam)."""
    features = vectorizer.transform([message])
    spam_column = list(model.classes_).index("spam")
    return model.predict(features)[0], model.predict_proba(features)[0][spam_column]


if __name__ == "__main__":
    vectorizer, model, y_test, y_pred = train()
    print("Test messages:", len(y_test))
    print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
    print(classification_report(y_test, y_pred, digits=3))
    print("Confusion matrix (rows = actual, columns = predicted: ham, spam)")
    print(confusion_matrix(y_test, y_pred))
