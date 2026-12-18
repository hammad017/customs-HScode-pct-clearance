import time
import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from gatekeeper_guard import route_query

t0 = time.time()
print("1/4 Loading cleaned dataset...", flush=True)
df = pd.read_csv("data/processed/train_chapters.csv")

# Stratified 80/20 split across combined (chapter + source)
strat_key = df["chapter_label"] + "_" + df["source"]
train_df, test_df = train_test_split(
    df, test_size=0.20, random_state=42, stratify=strat_key
)

X_train, y_train = train_df["clean_text"], train_df["chapter_label"]
X_test, y_test = test_df["clean_text"], test_df["chapter_label"]

svm_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=10000, sublinear_tf=True, stop_words="english")),
    ("clf", CalibratedClassifierCV(LinearSVC(class_weight="balanced", random_state=42), cv=3)),
])

rf_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=10000, sublinear_tf=True, stop_words="english")),
    ("clf", RandomForestClassifier(n_estimators=100, max_depth=40, class_weight="balanced", random_state=42, n_jobs=1)),
])

print("2/4 Running 5-fold cross-validation & test evaluation...", flush=True)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in [("Calibrated Linear SVM", svm_pipeline), ("Random Forest", rf_pipeline)]:
    step_start = time.time()
    cv_scores = cross_val_score(model, X_train, y_train, cv=skf, scoring="f1_macro", n_jobs=1)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    test_f1 = f1_score(y_test, preds, average="macro")
    print(f"\n=== {name} ({time.time() - step_start:.2f}s) ===", flush=True)
    print(f"5-Fold CV Macro F1: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    print(f"Held-Out Overall Test Macro F1: {test_f1:.4f}")

print("\n3/4 Generating Linear SVM report & saving model...", flush=True)
svm_pipeline.fit(X_train, y_train)
y_pred = svm_pipeline.predict(X_test)
print("\n--- Overall Held-Out Classification Report (Linear SVM) ---")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

pk_test = test_df[test_df["source"] == "PK_Custom"]
if len(pk_test) > 0:
    pk_preds = svm_pipeline.predict(pk_test["clean_text"])
    pk_f1 = f1_score(pk_test["chapter_label"], pk_preds, average="macro")
    print(f"\n--- Pakistani Commercial Invoice Held-Out Benchmark ({len(pk_test)} rows) ---")
    print(f"PK Invoice Macro F1: {pk_f1:.4f}")

joblib.dump(svm_pipeline, "models/gatekeeper_svm.joblib")
print("\nSaved upgraded model to models/gatekeeper_svm.joblib", flush=True)

print("\n4/4 Running 3-Bucket Routing Check (ROUTE / MANUAL_REVIEW / NOT_IN_CATEGORY)...", flush=True)
sample_queries = [
    "100% cotton unstitched dyed lawn fabric",
    "6kw hybrid solar inverter lithium battery",
    "cold rolled stainless steel coils",
    "toyota corolla rear bumper abs plastic",
    "who is the prime minister of pakistan",
]

for query in sample_queries:
    res = route_query(svm_pipeline, query)
    target = res["chapter"] if res["chapter"] else "BLOCKED"
    print(
        f"Query: '{query}' | Status: {res['status']} -> {target} (Conf: {res['confidence']:.2f})"
    )

print(f"\nDone in {time.time() - t0:.2f} seconds.")