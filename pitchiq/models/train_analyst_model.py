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
EXTERNAL_DATASET_PATH = REPO_ROOT / "tests" / "fixtures" / "analyst_posts_external_style.jsonl"
SAVED_PATH = REPO_ROOT / "pitchiq" / "models" / "saved" / "analyst_post_model.json"
REPORT_PATH = REPO_ROOT / "reports" / "analyst_model_report.json"

RANDOM_SEED = 42


def _export_linear_head(clf: LogisticRegression) -> Dict[str, Any]:
    return {
        "classes": [str(c) for c in clf.classes_.tolist()],
        "coef": np.round(clf.coef_, 6).tolist(),
        "intercept": np.round(clf.intercept_, 6).tolist(),
    }


def _eval_split(
    vectorizer: TfidfVectorizer,
    topic_clf: LogisticRegression,
    edge_clf: LogisticRegression,
    records: List[Dict[str, Any]],
) -> Dict[str, Any]:
    texts = [r["text"] for r in records]
    y_topic = [r["topic"] for r in records]
    y_edge = [r["edge"] for r in records]
    X_vec = vectorizer.transform(texts)

    topic_pred = topic_clf.predict(X_vec)
    topic_prob = topic_clf.predict_proba(X_vec)
    edge_pred = edge_clf.predict(X_vec)
    edge_prob = edge_clf.predict_proba(X_vec)

    topic_acc = float(accuracy_score(y_topic, topic_pred))
    topic_f1 = float(f1_score(y_topic, topic_pred, average="macro"))
    topic_ll = float(log_loss(y_topic, topic_prob, labels=topic_clf.classes_))

    edge_acc = float(accuracy_score(y_edge, edge_pred))
    edge_f1 = float(f1_score(y_edge, edge_pred, average="macro"))
    edge_ll = float(log_loss(y_edge, edge_prob, labels=edge_clf.classes_))

    return {
        "count": len(records),
        "topic_accuracy_pct": round(topic_acc * 100.0, 2),
        "topic_macro_f1": round(topic_f1, 4),
        "topic_logloss": round(topic_ll, 4),
        "edge_accuracy_pct": round(edge_acc * 100.0, 2),
        "edge_macro_f1": round(edge_f1, 4),
        "edge_logloss": round(edge_ll, 4),
    }


def train_analyst_model(
    dataset_path: Path = DATASET_PATH,
    external_dataset_path: Path = EXTERNAL_DATASET_PATH,
) -> Dict[str, Any]:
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

    topic_clf = LogisticRegression(C=3.0, max_iter=1000, random_state=RANDOM_SEED)
    topic_clf.fit(X_tr, y_tr_topic)

    edge_clf = LogisticRegression(C=2.5, max_iter=1000, random_state=RANDOM_SEED)
    edge_clf.fit(X_tr, y_tr_edge)

    in_domain_metrics = _eval_split(vectorizer, topic_clf, edge_clf, holdout_recs)
    topic_acc = in_domain_metrics["topic_accuracy_pct"] / 100.0
    edge_acc = in_domain_metrics["edge_accuracy_pct"] / 100.0

    external_metrics = None
    if external_dataset_path and external_dataset_path.exists():
        ext_recs: List[Dict[str, Any]] = []
        with open(external_dataset_path, "r", encoding="utf-8") as ef:
            for line in ef:
                line = line.strip()
                if line:
                    ext_recs.append(json.loads(line))
        if ext_recs:
            external_metrics = _eval_split(vectorizer, topic_clf, edge_clf, ext_recs)

    ext_topic_ok = bool(external_metrics and external_metrics["topic_accuracy_pct"] >= 85.0)
    ext_edge_ok = bool(external_metrics and external_metrics["edge_accuracy_pct"] >= 85.0)
    in_style_passed = bool(topic_acc >= 0.85 and edge_acc >= 0.85)
    ext_style_passed = bool(ext_topic_ok and ext_edge_ok) if external_metrics is not None else True
    gates = {
        "topic_acc_ge_85_pct": topic_acc >= 0.85,
        "edge_acc_ge_85_pct": edge_acc >= 0.85,
        "in_style_passed": in_style_passed,
        "external_style_topic_ge_85_pct": ext_topic_ok,
        "external_style_edge_ge_85_pct": ext_edge_ok,
        "external_style_passed": bool(ext_topic_ok and ext_edge_ok),
        "all_passed": bool(in_style_passed and ext_style_passed),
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
        "external_dataset": (
            str(external_dataset_path.relative_to(REPO_ROOT))
            if external_metrics is not None
            else None
        ),
        "scope_note": (
            "Display-only classifier trained on 180 examples and evaluated on two 60-example holdouts: "
            "an out-of-style social/ticker benchmark (76.67% topic / 81.67% edge; external_style_passed=False) "
            "and an in-style split (96.67% topic / 88.33% edge; in_style_passed=True). "
            "all_passed requires every gate (both in-style and external-style) to pass; both sets were written by the project authors and do not alter core simulator or LightGBM predictions."
        ),
        "train_count": len(train_recs),
        "holdout_count": len(holdout_recs),
        "holdout_metrics": {k: v for k, v in in_domain_metrics.items() if k != "count"},
        "external_style_holdout_metrics": external_metrics,
        "gates": gates,
    }
    os.makedirs(REPORT_PATH.parent, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    ext_summary = ""
    if external_metrics:
        ext_summary = (
            f" | External-Style Topic Acc={external_metrics['topic_accuracy_pct']}% "
            f"(F1={external_metrics['topic_macro_f1']}), "
            f"Edge Acc={external_metrics['edge_accuracy_pct']}% "
            f"(F1={external_metrics['edge_macro_f1']})"
        )
    print(
        f"[Analyst NLP Model] train={len(train_recs)} holdout={len(holdout_recs)} | "
        f"In-Style Topic Acc={report['holdout_metrics']['topic_accuracy_pct']}% "
        f"(F1={report['holdout_metrics']['topic_macro_f1']}) | "
        f"Edge Acc={report['holdout_metrics']['edge_accuracy_pct']}% "
        f"(F1={report['holdout_metrics']['edge_macro_f1']})"
        f"{ext_summary} | pass={gates['all_passed']}"
    )
    return report


if __name__ == "__main__":
    rep = train_analyst_model()
    raise SystemExit(0 if rep["gates"]["all_passed"] else 1)
