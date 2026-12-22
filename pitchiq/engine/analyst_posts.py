"""
Pure-JSON Analyst & Cricketer Post NLP Classifier + Multi-Source Feed Accumulator.

Fetches sanctioned public cricket RSS analyst/editorial feeds (ESPNcricinfo News RSS,
BBC Sport Cricket RSS) and ingests submitted cricketer/analyst notes or commentary,
scoring each item into structured tactical topics and batting/bowling edges in <1ms.
Zero pickle; weights are loaded from `pitchiq/models/saved/analyst_post_model.json`.
"""

import html
import json
import math
import re
import time
import defusedxml.ElementTree as ET
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.request import Request, urlopen

SAVED_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "saved" / "analyst_post_model.json"
TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")

PUBLIC_ANALYST_FEEDS = [
    {
        "source": "ESPNcricinfo RSS",
        "url": "https://www.espncricinfo.com/rss/content/story/feeds/0.xml",
        "role": "Editorial & Analysts",
        "provenance": "PUBLIC_NEWS_RSS",
    },
    {
        "source": "BBC Sport Cricket RSS",
        "url": "https://feeds.bbci.co.uk/sport/cricket/rss.xml",
        "role": "Journalists & Ex-Pros",
        "provenance": "PUBLIC_NEWS_RSS",
    },
]

_TAG_STRIP_RE = re.compile(r"<[^>]+>")


def _clean_html_text(raw: str) -> str:
    if not raw:
        return ""
    stripped = _TAG_STRIP_RE.sub(" ", html.unescape(raw))
    return re.sub(r"\s+", " ", stripped).strip()


def _softmax(logits: List[float]) -> List[float]:
    if not logits:
        return []
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


class AnalystPostClassifier:
    """Fast pure-Python TF-IDF (1,2)-gram + LogisticRegression dual-head classifier."""

    def __init__(self, model_path: Path = SAVED_MODEL_PATH):
        self.model_path = Path(model_path)
        self.loaded = False
        self.model_version = "unloaded"
        self.vocabulary: Dict[str, int] = {}
        self.idf: List[float] = []
        self.topic_head: Dict[str, Any] = {}
        self.edge_head: Dict[str, Any] = {}
        self.load()

    def load(self) -> bool:
        if not self.model_path.exists():
            self.loaded = False
            return False
        with open(self.model_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.model_version = str(data.get("model_version", "0.1.0"))
        self.vocabulary = {str(k): int(v) for k, v in data["vocabulary"].items()}
        self.idf = [float(x) for x in data["idf"]]
        self.topic_head = data["topic_head"]
        self.edge_head = data["edge_head"]
        self.loaded = True
        return True

    def _vectorize(self, text: str) -> Dict[int, float]:
        tokens = TOKEN_RE.findall((text or "").lower())
        counts: Dict[int, int] = {}
        n_tok = len(tokens)
        for i, tok in enumerate(tokens):
            idx = self.vocabulary.get(tok)
            if idx is not None:
                counts[idx] = counts.get(idx, 0) + 1
            if i + 1 < n_tok:
                bg = f"{tok} {tokens[i + 1]}"
                bg_idx = self.vocabulary.get(bg)
                if bg_idx is not None:
                    counts[bg_idx] = counts.get(bg_idx, 0) + 1

        if not counts:
            return {}

        vec: Dict[int, float] = {}
        sq_norm = 0.0
        for idx, cnt in counts.items():
            tf = 1.0 + math.log(cnt)
            val = tf * self.idf[idx]
            vec[idx] = val
            sq_norm += val * val
        norm = math.sqrt(sq_norm)
        if norm > 0.0:
            inv = 1.0 / norm
            for idx in vec:
                vec[idx] *= inv
        return vec

    @staticmethod
    def _predict_head(vec: Dict[int, float], head: Dict[str, Any]) -> Dict[str, float]:
        classes: List[str] = head.get("classes", [])
        coef = head.get("coef", [])
        intercept = head.get("intercept", [])
        if not classes:
            return {}
        logits: List[float] = []
        for c_i in range(len(classes)):
            s = float(intercept[c_i])
            w_row = coef[c_i]
            for idx, val in vec.items():
                s += val * float(w_row[idx])
            logits.append(s)
        probs = _softmax(logits)
        return {classes[i]: probs[i] for i in range(len(classes))}

    def classify(self, text: str) -> Dict[str, Any]:
        if not self.loaded and not self.load():
            return {
                "topic": "BALL_EVENT",
                "topic_confidence": 0.0,
                "topic_probs": {},
                "edge": "NEUTRAL",
                "edge_confidence": 0.0,
                "edge_probs": {},
                "signed_edge_score": 0.0,
                "model_loaded": False,
            }

        vec = self._vectorize(text)
        t_probs = self._predict_head(vec, self.topic_head)
        e_probs = self._predict_head(vec, self.edge_head)

        top_topic = max(t_probs.items(), key=lambda kv: kv[1]) if t_probs else ("BALL_EVENT", 0.0)
        top_edge = max(e_probs.items(), key=lambda kv: kv[1]) if e_probs else ("NEUTRAL", 0.0)
        signed_edge = float(e_probs.get("BATTING_EDGE", 0.0) - e_probs.get("BOWLING_EDGE", 0.0))

        return {
            "topic": top_topic[0],
            "topic_confidence": round(float(top_topic[1]), 4),
            "topic_probs": {k: round(float(v), 4) for k, v in t_probs.items()},
            "edge": top_edge[0],
            "edge_confidence": round(float(top_edge[1]), 4),
            "edge_probs": {k: round(float(v), 4) for k, v in e_probs.items()},
            "signed_edge_score": round(signed_edge, 4),
            "model_loaded": True,
        }


class AnalystFeedAccumulator:
    """Collects, classifies, filters, and summarizes public news & cricketer/analyst posts."""

    def __init__(self, classifier: Optional[AnalystPostClassifier] = None):
        self.classifier = classifier or AnalystPostClassifier()
        self.posts: List[Dict[str, Any]] = []
        self._seen_keys: set = set()
        self._last_rss_fetch_ts: float = 0.0
        self._last_rss_status: Dict[str, Any] = {}

    def clear(self) -> None:
        self.posts.clear()
        self._seen_keys.clear()
        self._last_rss_fetch_ts = 0.0

    def add_post(
        self,
        text: str,
        author: str = "Cricket Analyst",
        role: str = "Analyst",
        source: str = "ANALYST_NOTE",
        url: Optional[str] = None,
        published_at: Optional[str] = None,
        ball_seq: Optional[int] = None,
        provenance: str = "SUBMITTED_POST",
    ) -> Dict[str, Any]:
        clean = _clean_html_text(text)
        if not clean:
            raise ValueError("Post text cannot be empty.")
        dedupe_key = (source.strip().lower(), clean[:140].lower())
        if dedupe_key in self._seen_keys:
            for existing in self.posts:
                if existing.get("_dedupe_key") == dedupe_key:
                    return {k: v for k, v in existing.items() if k != "_dedupe_key"}

        cls_out = self.classifier.classify(clean)
        entry: Dict[str, Any] = {
            "id": f"post_{len(self.posts) + 1}",
            "author": author.strip() or "Cricket Analyst",
            "role": role.strip() or "Analyst",
            "source": source.strip() or "ANALYST_NOTE",
            "provenance": provenance,
            "url": url,
            "published_at": published_at or datetime.now().isoformat(),
            "ball_seq": ball_seq,
            "text": clean,
            "topic": cls_out["topic"],
            "topic_confidence": cls_out["topic_confidence"],
            "edge": cls_out["edge"],
            "edge_confidence": cls_out["edge_confidence"],
            "signed_edge_score": cls_out["signed_edge_score"],
            "_dedupe_key": dedupe_key,
        }
        self._seen_keys.add(dedupe_key)
        self.posts.append(entry)
        return {k: v for k, v in entry.items() if k != "_dedupe_key"}

    def fetch_public_rss_posts(self, timeout_sec: float = 4.0, force: bool = False) -> Dict[str, Any]:
        now = time.time()
        if not force and (now - self._last_rss_fetch_ts) < 90.0 and self._last_rss_status:
            return self._last_rss_status

        added = 0
        feed_statuses: List[Dict[str, Any]] = []
        for feed in PUBLIC_ANALYST_FEEDS:
            url = feed["url"]
            try:
                req = Request(url, headers={"User-Agent": "PitchIQ/0.1 (Cricket Analytics Research)"})
                with urlopen(req, timeout=timeout_sec) as resp:
                    raw_xml = resp.read().decode("utf-8", errors="replace")
                root = ET.fromstring(raw_xml)
                items = root.findall(".//item")[:10]
                feed_count = 0
                for item in items:
                    title = _clean_html_text(item.findtext("title") or "")
                    desc = _clean_html_text(item.findtext("description") or "")
                    link = (item.findtext("link") or "").strip() or None
                    pub = (item.findtext("pubDate") or "").strip() or None
                    combined = f"{title}. {desc}".strip(". ")
                    if not combined:
                        continue
                    prev_len = len(self.posts)
                    self.add_post(
                        text=combined,
                        author=feed["source"],
                        role=feed["role"],
                        source=feed["source"],
                        url=link,
                        published_at=pub,
                        provenance=feed["provenance"],
                    )
                    if len(self.posts) > prev_len:
                        added += 1
                    feed_count += 1
                feed_statuses.append({"source": feed["source"], "status": "ok", "items_parsed": feed_count})
            except Exception as exc:
                feed_statuses.append({"source": feed["source"], "status": "unavailable", "error": str(exc)[:120]})

        self._last_rss_fetch_ts = now
        self._last_rss_status = {"added": added, "feeds": feed_statuses, "fetched_at": datetime.now().isoformat()}
        return self._last_rss_status

    def summarize(
        self,
        match_keywords: Optional[List[str]] = None,
        limit: int = 12,
    ) -> Dict[str, Any]:
        kw = [k.strip().lower() for k in (match_keywords or []) if k and len(k.strip()) >= 3]
        scored: List[Dict[str, Any]] = []
        for raw_post in self.posts:
            p = {k: v for k, v in raw_post.items() if k != "_dedupe_key"}
            txt_l = f"{p['text']} {p['author']}".lower()
            hits = [k for k in kw if k in txt_l]
            p["matched_keywords"] = hits
            p["match_relevant"] = bool(hits) if kw else True
            scored.append(p)

        # Prefer match-relevant posts and newest additions first
        scored.sort(key=lambda item: (1 if item["match_relevant"] else 0, self.posts.index(next(rp for rp in self.posts if rp["id"] == item["id"]))), reverse=True)

        active_subset = [s for s in scored if s["match_relevant"]] or scored
        bat_cnt = sum(1 for s in active_subset if s["edge"] == "BATTING_EDGE")
        bowl_cnt = sum(1 for s in active_subset if s["edge"] == "BOWLING_EDGE")
        neu_cnt = sum(1 for s in active_subset if s["edge"] == "NEUTRAL")
        net_score = (
            sum(s["signed_edge_score"] for s in active_subset) / len(active_subset)
            if active_subset else 0.0
        )

        if net_score >= 0.15:
            consensus = "BATTING_EDGE"
        elif net_score <= -0.15:
            consensus = "BOWLING_EDGE"
        else:
            consensus = "BALANCED"

        topic_counts: Dict[str, int] = {}
        for s in active_subset:
            topic_counts[s["topic"]] = topic_counts.get(s["topic"], 0) + 1

        return {
            "total_posts": len(scored),
            "relevant_posts": sum(1 for s in scored if s["match_relevant"]),
            "consensus_edge": consensus,
            "net_signed_edge": round(float(net_score), 4),
            "edge_breakdown": {
                "BATTING_EDGE": bat_cnt,
                "BOWLING_EDGE": bowl_cnt,
                "NEUTRAL": neu_cnt,
            },
            "topic_counts": topic_counts,
            "posts": scored[:limit],
            "rss_status": self._last_rss_status,
        }


analyst_classifier = AnalystPostClassifier()
analyst_feed = AnalystFeedAccumulator(classifier=analyst_classifier)
