"""Preprocessing and prediction. Training and the app share clean()."""
import re
from pathlib import Path
import joblib

THRESHOLD = 0.50  # below this, ask for human review
SENTIMENT = {"joy": "Positive", "love": "Positive", "sadness": "Negative",
             "anger": "Negative", "fear": "Negative", "surprise": "Unclear"}

CONTRACTIONS = {
    "dont": "do not", 
    "doesnt": "does not",
    "didnt": "did not",
    "isnt": "is not",
    "arent": "are not",
    "wasnt": "was not",
    "werent": "were not",
    "cant": "can not",
    "cannot": "can not",
    "couldnt": "could not",
    "wont": "will not",
    "wouldnt": "would not",
    "shouldnt": "should not",
    "havent": "have not",
    "hasnt": "has not",
    "aint": "is not"}

NEGATORS = {"not", "no", "never"}
FILLERS = {"very", "so", "really", "too", "that", "a", "an", "the", "feel", "feeling", "at", "all"}


def clean(text):
    """'I didn't feel very happy!' -> 'i did not_happy'"""
    text = str(text).lower().replace("'", "").replace("\u2019", "")
    words = " ".join(CONTRACTIONS.get(w, w) for w in re.sub(r"[^a-z\s]", " ", text).split()).split()
    out, negate = [], False
    for w in words:
        if w in NEGATORS:
            negate = True
        elif negate and w not in FILLERS:
            out.append("not_" + w)  # 'not happy' becomes its own feature
            negate = False
        elif not negate:
            out.append(w)
    if negate:
        out.append("not")
    return " ".join(out)


_model = None


def predict(text):
    global _model
    if _model is None:
        _model = joblib.load(Path(__file__).parent / "model.joblib")
    x = _model[:-1].transform([clean(text)])
    if x.nnz == 0:
        return {"label": None, "sentiment": "Unclear", "confidence": 0.0, "unsure": True}
    probs = _model[-1].predict_proba(x)[0]
    best = probs.argmax()
    label, confidence = str(_model[-1].classes_[best]), float(probs[best])
    return {"label": label, "sentiment": SENTIMENT[label], "confidence": confidence,
            "unsure": confidence < THRESHOLD}
