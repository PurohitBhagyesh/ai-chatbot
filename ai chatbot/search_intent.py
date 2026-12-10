"""Train and evaluate the local web-search suggestion classifier."""

import csv
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline

DATA_DIR = Path(__file__).with_name("data")


def load_examples(split):
    with (DATA_DIR / f"search_intent_{split}.tsv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file, delimiter="\t"))
    return [row["prompt"] for row in rows], [row["label"] for row in rows]


def train_search_classifier():
    prompts, labels = load_examples("train")
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        LogisticRegression(random_state=42),
    )
    return model.fit(prompts, labels)


if __name__ == "__main__":
    prompts, expected = load_examples("test")
    predicted = train_search_classifier().predict(prompts)
    labels = ["local", "search"]
    print(classification_report(expected, predicted, labels=labels, zero_division=0))
    print("Confusion matrix (rows actual, columns predicted: local, search)")
    print(confusion_matrix(expected, predicted, labels=labels))
