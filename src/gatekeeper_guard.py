import re
import numpy as np


def clean_trade_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(
        r"\b\d+\s*(pcs|pieces|kg|kgs|tons|mt|ctn|cartons|boxes|bags|bales|coils|sets|pallets)\b",
        " ",
        text,
    )
    text = re.sub(r"[^a-z0-9\s%]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def route_query(pipeline, query: str, conf_threshold: float = 0.55) -> dict:
    cleaned = clean_trade_text(query)
    tfidf = pipeline.named_steps["tfidf"]
    cal_clf = pipeline.named_steps["clf"]
    analyzer = tfidf.build_analyzer()

    # Check 1: At least 75% of the words must exist in our trade vocabulary
    tokens = analyzer(cleaned)
    unigrams = [t for t in tokens if " " not in t]
    in_vocab = [t for t in unigrams if t in tfidf.vocabulary_]
    vocab_coverage = len(in_vocab) / max(len(unigrams), 1)

    if len(in_vocab) == 0 or vocab_coverage < 0.50:
        return {
            "status": "NOT_IN_CATEGORY",
            "chapter": None,
            "confidence": 0.0,
            "margin": -1.0,
            "reason": f"Out-of-scope words ({len(in_vocab)}/{len(unigrams)} trade terms matched).",
        }

    # Check 2: Raw SVM score must be positive (inside the trained trade boundary)
    vec = tfidf.transform([cleaned])
    raw_margins = np.mean(
        [cc.estimator.decision_function(vec)[0] for cc in cal_clf.calibrated_classifiers_],
        axis=0,
    )
    max_margin = float(raw_margins.max())

    if max_margin <= 0.0:
        return {
            "status": "NOT_IN_CATEGORY",
            "chapter": None,
            "confidence": 0.0,
            "margin": round(max_margin, 3),
            "reason": f"Negative SVM margin ({max_margin:+.2f}); outside trained chapters.",
        }

    # Check 3: Probability confidence check
    probs = pipeline.predict_proba([cleaned])[0]
    best_idx = int(probs.argmax())
    best_chapter = str(pipeline.classes_[best_idx])
    confidence = float(probs[best_idx])

    if confidence < conf_threshold:
        return {
            "status": "MANUAL_REVIEW",
            "chapter": best_chapter,
            "confidence": round(confidence, 3),
            "margin": round(max_margin, 3),
            "reason": f"Low confidence ({confidence:.2f} < {conf_threshold:.2f}); needs human review.",
        }

    return {
        "status": "ROUTE",
        "chapter": best_chapter,
        "confidence": round(confidence, 3),
        "margin": round(max_margin, 3),
        "reason": "High-confidence deterministic chapter match.",
    }