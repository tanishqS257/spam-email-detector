"""
Check whether an email is spam.

Usage:
    python predict.py                      # interactive mode: paste emails one by one
    python predict.py "Your text here"     # check a single message
    python predict.py --file email.txt     # check a message stored in a file
"""
import argparse
import os
import sys

import joblib
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "model", "spam_model.joblib")


def load_model():
    if not os.path.exists(MODEL_PATH):
        sys.exit("Model not found. Run: python generate_data.py && python train_model.py")
    return joblib.load(MODEL_PATH)


def classify(model, text, threshold=0.5):
    """Return (label, spam_probability) for one email."""
    prob = float(model.predict_proba([text])[0][1])
    label = "SPAM" if prob >= threshold else "NOT SPAM"
    return label, prob


def top_words(model, text, k=5):
    """Words in this email that pushed the decision towards spam or ham."""
    vectorizer = model.steps[0][1]
    clf = model.steps[-1][1]
    x = vectorizer.transform([text]).toarray()[0]
    names = vectorizer.get_feature_names_out()

    if hasattr(clf, "coef_"):                       # Logistic Regression
        weights = clf.coef_[0]
    else:                                           # Naive Bayes
        weights = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]

    contrib = x * weights
    present = np.where(x > 0)[0]
    order = present[np.argsort(contrib[present])]   # ascending: most ham -> most spam
    spam_words = [(names[i], contrib[i]) for i in order[::-1] if contrib[i] > 0][:k]
    ham_words = [(names[i], contrib[i]) for i in order if contrib[i] < 0][:k]
    return spam_words, ham_words


def show_result(model, text):
    label, prob = classify(model, text)
    spam_words, ham_words = top_words(model, text)
    print("\n" + "-" * 50)
    print(f"Result      : {label}")
    print(f"Spam chance : {prob * 100:.1f}%")
    if spam_words:
        print("Spam signals: " + ", ".join(w for w, _ in spam_words))
    if ham_words:
        print("Safe signals: " + ", ".join(w for w, _ in ham_words))
    print("-" * 50 + "\n")


def interactive(model):
    print("Email Spam Detector - paste an email, then press Enter twice.")
    print("Type 'quit' and press Enter to exit.\n")
    while True:
        lines = []
        try:
            first = input("Email> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if first.strip().lower() == "quit":
            break
        lines.append(first)
        while True:                       # allow multi-line emails
            try:
                line = input()
            except (EOFError, KeyboardInterrupt):
                break
            if line.strip() == "":
                break
            lines.append(line)
        text = "\n".join(lines).strip()
        if text:
            show_result(model, text)


def main():
    parser = argparse.ArgumentParser(description="Email spam detector")
    parser.add_argument("text", nargs="?", help="Email text to check")
    parser.add_argument("--file", help="Path to a text file containing an email")
    args = parser.parse_args()

    model = load_model()
    if args.file:
        with open(args.file, encoding="utf-8") as f:
            show_result(model, f.read())
    elif args.text:
        show_result(model, args.text)
    else:
        interactive(model)


if __name__ == "__main__":
    main()
