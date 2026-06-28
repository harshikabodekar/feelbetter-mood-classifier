# ════════════════════════════════════════════════════════════════════
#  feelbetter — mood classifier training script
#  Trains a model to read text and predict one of 5 feelbetter moods.
# ════════════════════════════════════════════════════════════════════

# ── imports ──
from datasets import load_dataset          # to download the emotion dataset
from sklearn.feature_extraction.text import TfidfVectorizer  # turns text → numbers
from sklearn.linear_model import LogisticRegression          # our ML model
from sklearn.metrics import accuracy_score, classification_report
import joblib                               # to save the trained model
import pandas as pd

print("📥 downloading the emotion dataset...")

# ── STEP 1: load the dataset ──
# dair-ai/emotion has tweets labeled with 6 emotions:
# 0=sadness, 1=joy, 2=love, 3=anger, 4=fear, 5=surprise
dataset = load_dataset("dair-ai/emotion")

# convert to pandas dataframes (easier to work with)
train_df = pd.DataFrame(dataset["train"])
test_df  = pd.DataFrame(dataset["test"])

print(f"✅ loaded {len(train_df)} training examples, {len(test_df)} test examples")

# ── STEP 2: map the 6 emotions → feelbetter's 5 moods ──
# their emotion (number) → our mood (word)
EMOTION_TO_MOOD = {
    0: "heavy",        # sadness  → heavy
    1: "full",         # joy      → full
    2: "full",         # love     → full
    3: "overwhelmed",  # anger    → overwhelmed
    4: "overwhelmed",  # fear     → overwhelmed
    5: "okayish",      # surprise → okayish
}

# apply the mapping to create a new "mood" column
train_df["mood"] = train_df["label"].map(EMOTION_TO_MOOD)
test_df["mood"]  = test_df["label"].map(EMOTION_TO_MOOD)

print("🔄 mapped emotions → feelbetter moods")
print(train_df["mood"].value_counts())  # show how many of each mood

# ── STEP 3: turn text into numbers (TF-IDF) ──
# ML models can't read words — TF-IDF converts text into numerical features
# based on how important each word is.
print("🔢 converting text to numbers (TF-IDF)...")
vectorizer = TfidfVectorizer(
    max_features=5000,    # use the top 5000 most useful words
    ngram_range=(1, 2),   # consider single words AND word pairs
    stop_words="english", # ignore common words like "the", "a"
)

X_train = vectorizer.fit_transform(train_df["text"])  # learn + transform
X_test  = vectorizer.transform(test_df["text"])       # transform only

y_train = train_df["mood"]
y_test  = test_df["mood"]

# ── STEP 4: train the model ──
print("🧠 training the model...")
model = LogisticRegression(max_iter=1000, C=1.0)
model.fit(X_train, y_train)

# ── STEP 5: test how accurate it is ──
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print(f"\n🎯 ACCURACY: {accuracy * 100:.1f}%\n")
print("detailed report:")
print(classification_report(y_test, predictions))

# ── STEP 6: save the trained model + vectorizer ──
# we save BOTH because we need the same vectorizer to process new text later
joblib.dump(model, "mood_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")
print("💾 saved! → mood_model.pkl + vectorizer.pkl")
print("✅ done! your mood classifier is trained.")