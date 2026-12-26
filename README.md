# Emotion Lens (Logistic Regression)
TF-IDF (words and word pairs) with Logistic Regression, shown as sentiment.

1. Put train.txt (and val.txt, test.txt if available) in data/
2. pip install -r requirements.txt
3. python train.py
4. python app.py, then open http://127.0.0.1:8000

Preprocessing: all words kept, contractions expanded, "not happy" joined into not_happy.
Some negation examples are hand-written and added to training only, so simple
negations are taught, not learned from the tweets. Sarcasm and complex negation can fail.
