"""Train Logistic Regression:  python train.py"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from model import clean

# Hand-written negation examples, added to TRAINING data only.
NEGATED = {
    "sadness": ["happy", "good", "glad", "okay", "fine", "great", "excited", "satisfied"],
    "joy": ["sad", "bad", "upset", "unhappy", "worried", "angry"],
}
TEMPLATES = ["i am not {}", "i do not feel {}", "this is not {}", "not {} at all", "i am not feeling very {}"]


def read(path):
    return pd.read_csv(path, sep=";", header=None, names=["text", "emotion"]).dropna()


data = Path("data")
train = read(data / "train.txt")
if (data / "val.txt").exists() and (data / "test.txt").exists():
    val, test = read(data / "val.txt"), read(data / "test.txt")
else:
    train, rest = train_test_split(train, test_size=0.30, stratify=train.emotion, random_state=42)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest.emotion, random_state=42)

for frame in (train, val, test):
    frame["clean"] = frame.text.map(clean)
train = train.drop_duplicates("clean")
val, test = val[~val.clean.isin(train.clean)], test[~test.clean.isin(train.clean)]

extra = pd.DataFrame([(clean(t.format(w)), label) for label, words in NEGATED.items()
                      for w in words for t in TEMPLATES], columns=["clean", "emotion"])
full = pd.concat([train[["clean", "emotion"]], extra])

best_score, best = -1, None
for c in [1, 3, 10, 30]:  # choose regularisation on validation data
    pipe = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"\S+"),
        LogisticRegression(C=c, max_iter=3000, class_weight="balanced"))
    pipe.fit(full.clean, full.emotion)
    score = f1_score(val.emotion, pipe.predict(val.clean), average="macro")
    print(f"C={c:<3} validation macro F1 = {score:.4f}")
    if score > best_score:
        best_score, best = score, pipe

print("\nTEST SET")
print(classification_report(test.emotion, best.predict(test.clean), digits=4))
joblib.dump(best, "model.joblib")
print("Saved model.joblib")
