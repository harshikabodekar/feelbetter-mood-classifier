import joblib

model = joblib.load("mood_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

import re
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

tests = [
    "i feel so empty and numb, like nothing matters",
    "i feel so alone and everything is too much",
    "today was amazing, i'm so happy and grateful",
    "i'm so angry i could scream right now",
    "i don't really feel anything anymore",
]

for text in tests:
    X = vectorizer.transform([clean_text(text)])
    mood = model.predict(X)[0]
    print(f"'{text}'\n  → {mood}\n")