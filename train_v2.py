# ════════════════════════════════════════════════════════════════════
#  feelbetter — mood classifier v2
#  Combines dair-ai (clean base) + CrowdFlower "empty" examples,
#  cleans the text, and trains a 5-mood model.
# ════════════════════════════════════════════════════════════════════

from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib
import pandas as pd
import re   # 're' = regular expressions, used for cleaning text patterns

# ════════════════════════════════════════════════════════════════════
#  STEP 0: a text-cleaning function (used on ALL data)
# ════════════════════════════════════════════════════════════════════
def clean_text(text):
    text = str(text).lower()                       # lowercase everything
    text = re.sub(r"@\w+", "", text)               # remove @mentions (@tiffanylue)
    text = re.sub(r"http\S+|www\S+", "", text)     # remove URLs
    text = re.sub(r"[^a-z\s]", " ", text)          # keep only letters + spaces
    text = re.sub(r"\s+", " ", text).strip()       # collapse extra spaces
    return text

# ════════════════════════════════════════════════════════════════════
#  STEP 1: load dair-ai (our clean base — 4 moods)
# ════════════════════════════════════════════════════════════════════
print("📥 loading dair-ai emotion dataset...")
dataset = load_dataset("dair-ai/emotion")
dair = pd.concat([
    pd.DataFrame(dataset["train"]),
    pd.DataFrame(dataset["test"]),
    pd.DataFrame(dataset["validation"]),
], ignore_index=True)

# map dair-ai's 6 emotions → our moods
DAIR_MAP = {
    0: "heavy",        # sadness
    1: "full",         # joy
    2: "full",         # love
    3: "overwhelmed",  # anger
    4: "overwhelmed",  # fear
    5: "okayish",      # surprise
}
dair["mood"] = dair["label"].map(DAIR_MAP)
dair = dair[["text", "mood"]]   # keep only what we need
print(f"✅ dair-ai: {len(dair)} rows")

# ════════════════════════════════════════════════════════════════════
#  STEP 2: load CrowdFlower CSV — pull ONLY the "empty" examples
# ════════════════════════════════════════════════════════════════════
print("📥 loading CrowdFlower tweet_emotions.csv...")
cf = pd.read_csv("tweet_emotions.csv")
print(f"   raw CrowdFlower rows: {len(cf)}")
print(f"   columns: {list(cf.columns)}")

# the CSV has columns: tweet_id, sentiment, content
# keep ONLY rows labeled "empty"
empty_rows = cf[cf["sentiment"] == "empty"].copy()
empty_rows = empty_rows.rename(columns={"content": "text"})
empty_rows["mood"] = "empty"
empty_rows = empty_rows[["text", "mood"]]
print(f"✅ found {len(empty_rows)} 'empty' examples")

# ════════════════════════════════════════════════════════════════════
#  STEP 3: combine both, then CLEAN all text
# ════════════════════════════════════════════════════════════════════
print("🔄 combining + cleaning...")
combined = pd.concat([dair, empty_rows], ignore_index=True)

# apply our cleaning function to every row
combined["text"] = combined["text"].apply(clean_text)

# drop rows that became empty or too short after cleaning (junk)
combined = combined[combined["text"].str.len() > 3].reset_index(drop=True)

print(f"✅ combined total: {len(combined)} rows")
print("mood distribution:")
print(combined["mood"].value_counts())

# ════════════════════════════════════════════════════════════════════
#  STEP 4: split into train/test (80/20)
# ════════════════════════════════════════════════════════════════════
from sklearn.model_selection import train_test_split
X_train_text, X_test_text, y_train, y_test = train_test_split(
    combined["text"], combined["mood"],
    test_size=0.2, random_state=42, stratify=combined["mood"],
)

# ════════════════════════════════════════════════════════════════════
#  STEP 5: TF-IDF + train
# ════════════════════════════════════════════════════════════════════
print("🔢 vectorizing...")
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words="english")
X_train = vectorizer.fit_transform(X_train_text)
X_test  = vectorizer.transform(X_test_text)

print("🧠 training...")
# class_weight="balanced" helps the smaller classes (empty, okayish)
model = LogisticRegression(max_iter=1000, class_weight="balanced")
model.fit(X_train, y_train)

# ════════════════════════════════════════════════════════════════════
#  STEP 6: evaluate
# ════════════════════════════════════════════════════════════════════
preds = model.predict(X_test)
acc = accuracy_score(y_test, preds)
print(f"\n🎯 ACCURACY: {acc*100:.1f}%\n")
print(classification_report(y_test, preds))

# ════════════════════════════════════════════════════════════════════
#  STEP 7: save (overwrites the old model)
# ════════════════════════════════════════════════════════════════════
joblib.dump(model, "mood_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")
print("💾 saved → mood_model.pkl + vectorizer.pkl")
print("✅ done!")