"""
Trains and evaluates the PitchIQ Analyst & Cricketer Post NLP Classifier:
- Topic head (6 classes): PITCH_CONDITIONS, TACTICAL_MATCHUP, MOMENTUM_SWING, INJURY_FORM, WEATHER_TOSS, BALL_EVENT
- Edge head (3 classes): BATTING_EDGE, BOWLING_EDGE, NEUTRAL
Exports pure JSON TF-IDF vocabulary, IDF weights, and linear coefficients (zero pickle).
"""

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DATASET_PATH = REPO_ROOT / "tests" / "fixtures" / "analyst_posts_labelled.jsonl"
SAVED_PATH = REPO_ROOT / "pitchiq" / "models" / "saved" / "analyst_post_model.json"
REPORT_PATH = REPO_ROOT / "reports" / "analyst_model_report.json"

RANDOM_SEED = 42


def _export_linear_head(clf: LogisticRegression) -> Dict[str, Any]:
    return {
        "classes": [str(c) for c in clf.classes_.tolist()],
        "coef": np.round(clf.coef_, 6).tolist(),
        "intercept": np.round(clf.intercept_, 6).tolist(),
    }


def train_analyst_model(dataset_path: Path = DATASET_PATH) -> Dict[str, Any]:
    records: List[Dict[str, Any]] = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    train_recs = [r for r in records if r.get("split") == "train"]
    holdout_recs = [r for r in records if r.get("split") == "holdout"]
    if not train_recs or not holdout_recs:
        raise ValueError("Dataset must contain both 'train' and 'holdout' splits.")

    X_tr_txt = [r["text"] for r in train_recs]
    y_tr_topic = [r["topic"] for r in train_recs]
    y_tr_edge = [r["edge"] for r in train_recs]

    X_ho_txt = [r["text"] for r in holdout_recs]
    y_ho_topic = [r["topic"] for r in holdout_recs]
    y_ho_edge = [r["edge"] for r in holdout_recs]

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        lowercase=True,
        token_pattern=r"(?u)\b\w\w+\b",
        sublinear_tf=True,
        norm="l2",
        min_df=1,
        max_features=3500,
    )
    X_tr = vectorizer.fit_transform(X_tr_txt)
    X_ho = vectorizer.transform(X_ho_txt)

    topic_clf = LogisticRegression(C=3.0, max_iter=1000, random_state=RANDOM_SEED)
    topic_clf.fit(X_tr, y_tr_topic)

    edge_clf = LogisticRegression(C=2.5, max_iter=1000, random_state=RANDOM_SEED)
    edge_clf.fit(X_tr, y_tr_edge)

    ho_topic_pred = topic_clf.predict(X_ho)
    ho_topic_prob = topic_clf.predict_proba(X_ho)
    ho_edge_pred = edge_clf.predict(X_ho)
    ho_edge_prob = edge_clf.predict_proba(X_ho)

    topic_acc = float(accuracy_score(y_ho_topic, ho_topic_pred))
    topic_f1 = float(f1_score(y_ho_topic, ho_topic_pred, average="macro"))
    topic_ll = float(log_loss(y_ho_topic, ho_topic_prob, labels=topic_clf.classes_))

    edge_acc = float(accuracy_score(y_ho_edge, ho_edge_pred))
    edge_f1 = float(f1_score(y_ho_edge, ho_edge_pred, average="macro"))
    edge_ll = float(log_loss(y_ho_edge, ho_edge_prob, labels=edge_clf.classes_))

    gates = {
        "topic_acc_ge_85_pct": topic_acc >= 0.85,
        "edge_acc_ge_85_pct": edge_acc >= 0.85,
        "all_passed": (topic_acc >= 0.85 and edge_acc >= 0.85),
    }

    vocab = {str(k): int(v) for k, v in vectorizer.vocabulary_.items()}
    artifact = {
        "model_version": "0.1.0",
        "trained_at": datetime.now().isoformat(),
        "random_seed": RANDOM_SEED,
        "vocabulary": vocab,
        "idf": np.round(vectorizer.idf_, 6).tolist(),
        "ngram_range": [1, 2],
        "sublinear_tf": True,
        "topic_head": _export_linear_head(topic_clf),
        "edge_head": _export_linear_head(edge_clf),
    }

    os.makedirs(SAVED_PATH.parent, exist_ok=True)
    with open(SAVED_PATH, "w", encoding="utf-8") as f:
        json.dump(artifact, f)

    report = {
        "generated_at": datetime.now().isoformat(),
        "dataset": str(dataset_path.relative_to(REPO_ROOT)),
        "scope_note": "Display-only classifier evaluated on a small 240-example hand-authored single-style benchmark (180 train / 60 holdout); does not alter core simulator or LightGBM predictions.",
        "train_count": len(train_recs),
        "holdout_count": len(holdout_recs),
        "holdout_metrics": {
            "topic_accuracy_pct": round(topic_acc * 100.0, 2),
            "topic_macro_f1": round(topic_f1, 4),
            "topic_logloss": round(topic_ll, 4),
            "edge_accuracy_pct": round(edge_acc * 100.0, 2),
            "edge_macro_f1": round(edge_f1, 4),
            "edge_logloss": round(edge_ll, 4),
        },
        "gates": gates,
    }
    os.makedirs(REPORT_PATH.parent, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(
        f"[Analyst NLP Model] train={len(train_recs)} holdout={len(holdout_recs)} | "
        f"Topic Acc={report['holdout_metrics']['topic_accuracy_pct']}% (F1={report['holdout_metrics']['topic_macro_f1']}) | "
        f"Edge Acc={report['holdout_metrics']['edge_accuracy_pct']}% (F1={report['holdout_metrics']['edge_macro_f1']}) | "
        f"pass={gates['all_passed']}"
    )
    return report


if __name__ == "__main__":
    rep = train_analyst_model()
    raise SystemExit(0 if rep["gates"]["all_passed"] else 1)
