# ════════════════════════════════════════════════════════════════════
#  feelbetter — mood classifier v3
#  LinearSVC + tuned TF-IDF for better sentence understanding
# ════════════════════════════════════════════════════════════════════

from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV  # gives us confidence scores
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
import joblib, pandas as pd, re

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ── load dair-ai (good for sentences) ──
print("📥 loading dair-ai...")
ds = load_dataset("dair-ai/emotion")
dair = pd.concat([pd.DataFrame(ds["train"]), pd.DataFrame(ds["test"]), pd.DataFrame(ds["validation"])], ignore_index=True)
DAIR_MAP = {0:"heavy", 1:"full", 2:"full", 3:"overwhelmed", 4:"overwhelmed", 5:"okayish"}
dair["mood"] = dair["label"].map(DAIR_MAP)
dair = dair[["text", "mood"]]

# ── load CrowdFlower "empty" only ──
print("📥 loading CrowdFlower empty examples...")
cf = pd.read_csv("tweet_emotions.csv")
empty = cf[cf["sentiment"] == "empty"].copy().rename(columns={"content":"text"})
empty["mood"] = "empty"
empty = empty[["text", "mood"]]

# ── combine + clean ──
combined = pd.concat([dair, empty], ignore_index=True)
combined["text"] = combined["text"].apply(clean_text)
combined = combined[combined["text"].str.len() > 3].reset_index(drop=True)
print(f"✅ total: {len(combined)} rows")
print(combined["mood"].value_counts())

# ── split ──
Xtr, Xte, ytr, yte = train_test_split(combined["text"], combined["mood"], test_size=0.2, random_state=42, stratify=combined["mood"])

# ── TF-IDF (tuned: more features, includes 3-word phrases) ──
print("🔢 vectorizing (tuned)...")
vec = TfidfVectorizer(max_features=8000, ngram_range=(1,3), stop_words="english", min_df=2, sublinear_tf=True)
Xtr_v = vec.fit_transform(Xtr)
Xte_v = vec.transform(Xte)

# ── LinearSVC wrapped so we get confidence scores too ──
print("🧠 training LinearSVC...")
base = LinearSVC(class_weight="balanced", C=0.5)
model = CalibratedClassifierCV(base)  # lets us get prediction probabilities later
model.fit(Xtr_v, ytr)

# ── evaluate ──
preds = model.predict(Xte_v)
acc = accuracy_score(yte, preds)
print(f"\n🎯 ACCURACY: {acc*100:.1f}%\n")
print(classification_report(yte, preds))

# ── save ──
joblib.dump(model, "mood_model.pkl")
joblib.dump(vec, "vectorizer.pkl")
print("💾 saved!")