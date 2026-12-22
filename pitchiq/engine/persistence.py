"""
SQLite WAL Persistent Runtime Store for PitchIQ.

Stores durable product state across restarts without interfering with read-only DuckDB
analytical archives: webhook subscriptions & delivery receipts, API audit logs, and
classified cricketer/analyst notes.
"""

import hashlib
import json
import os
import secrets
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_RUNTIME_DB = Path(__file__).resolve().parents[1] / "data" / "pitchiq_runtime.db"


class RuntimeStore:
    def __init__(self, db_path: Optional[str] = None):
        env_path = os.getenv("PITCHIQ_RUNTIME_DB")
        self.db_path = Path(db_path or env_path or DEFAULT_RUNTIME_DB)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        os.makedirs(self.db_path.parent, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=5.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS webhooks (
                        webhook_id TEXT PRIMARY KEY,
                        url TEXT NOT NULL,
                        events_json TEXT NOT NULL,
                        min_wpa_swing_pts REAL NOT NULL,
                        created_at REAL NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS webhook_deliveries (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        webhook_id TEXT NOT NULL,
                        event_type TEXT NOT NULL,
                        status_code INTEGER,
                        ok INTEGER NOT NULL,
                        error TEXT,
                        delivered_at REAL NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS audit_logs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        method TEXT NOT NULL,
                        path TEXT NOT NULL,
                        status_code INTEGER NOT NULL,
                        latency_ms REAL NOT NULL,
                        timestamp REAL NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS analyst_posts (
                        id TEXT PRIMARY KEY,
                        dedupe_key TEXT UNIQUE NOT NULL,
                        author TEXT NOT NULL,
                        role TEXT NOT NULL,
                        source TEXT NOT NULL,
                        provenance TEXT NOT NULL,
                        url TEXT,
                        published_at TEXT NOT NULL,
                        ball_seq INTEGER,
                        text TEXT NOT NULL,
                        topic TEXT NOT NULL,
                        topic_confidence REAL NOT NULL,
                        edge TEXT NOT NULL,
                        edge_confidence REAL NOT NULL,
                        signed_edge_score REAL NOT NULL,
                        created_at REAL NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS scored_matches (
                        match_id TEXT PRIMARY KEY,
                        format TEXT NOT NULL,
                        team1 TEXT NOT NULL,
                        team2 TEXT NOT NULL,
                        venue TEXT NOT NULL,
                        target INTEGER NOT NULL DEFAULT 0,
                        current_innings INTEGER NOT NULL DEFAULT 1,
                        status TEXT NOT NULL DEFAULT 'IN_PROGRESS',
                        actions_json TEXT NOT NULL DEFAULT '[]',
                        summary_json TEXT NOT NULL DEFAULT '{}',
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS app_settings (
                        key TEXT PRIMARY KEY,
                        value_json TEXT NOT NULL,
                        updated_at REAL NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS auth_sessions (
                        session_id_hash TEXT PRIMARY KEY,
                        csrf_token TEXT NOT NULL,
                        key_fingerprint TEXT NOT NULL,
                        created_at REAL NOT NULL,
                        expires_at REAL NOT NULL,
                        revoked INTEGER NOT NULL DEFAULT 0
                    );
                    """
                )
                conn.commit()
            finally:
                conn.close()

    # --- Webhooks ---
    def add_webhook(self, hook: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "INSERT OR REPLACE INTO webhooks (webhook_id, url, events_json, min_wpa_swing_pts, created_at) VALUES (?, ?, ?, ?, ?)",
                    (
                        str(hook["webhook_id"]),
                        str(hook["url"]),
                        json.dumps(hook.get("events", [])),
                        float(hook.get("min_wpa_swing_pts", 5.0)),
                        float(hook.get("created_at", time.time())),
                    ),
                )
                conn.commit()
                return dict(hook)
            finally:
                conn.close()

    def list_webhooks(self) -> List[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute("SELECT * FROM webhooks ORDER BY created_at ASC").fetchall()
                return [
                    {
                        "webhook_id": r["webhook_id"],
                        "url": r["url"],
                        "events": json.loads(r["events_json"]),
                        "min_wpa_swing_pts": r["min_wpa_swing_pts"],
                        "created_at": r["created_at"],
                    }
                    for r in rows
                ]
            finally:
                conn.close()

    def record_webhook_delivery(
        self, webhook_id: str, event_type: str, status_code: Optional[int], ok: bool, error: Optional[str] = None
    ) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "INSERT INTO webhook_deliveries (webhook_id, event_type, status_code, ok, error, delivered_at) VALUES (?, ?, ?, ?, ?, ?)",
                    (webhook_id, event_type, status_code, 1 if ok else 0, error, time.time()),
                )
                conn.commit()
            finally:
                conn.close()

    def list_webhook_deliveries(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT webhook_id, event_type, status_code, ok, error, delivered_at FROM webhook_deliveries ORDER BY id DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
                return [
                    {
                        "webhook_id": r["webhook_id"],
                        "event_type": r["event_type"],
                        "status_code": r["status_code"],
                        "ok": bool(r["ok"]),
                        "error": r["error"],
                        "delivered_at": r["delivered_at"],
                    }
                    for r in rows
                ]
            finally:
                conn.close()

    # --- Audit Logs ---
    def append_audit_log(self, entry: Dict[str, Any]) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "INSERT INTO audit_logs (method, path, status_code, latency_ms, timestamp) VALUES (?, ?, ?, ?, ?)",
                    (
                        str(entry["method"]),
                        str(entry["path"]),
                        int(entry["status_code"]),
                        float(entry["latency_ms"]),
                        float(entry["timestamp"]),
                    ),
                )
                conn.execute("DELETE FROM audit_logs WHERE id NOT IN (SELECT id FROM audit_logs ORDER BY id DESC LIMIT 2000)")
                conn.commit()
            finally:
                conn.close()

    def list_audit_logs(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT method, path, status_code, latency_ms, timestamp FROM audit_logs ORDER BY id DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
                return [dict(r) for r in reversed(rows)]
            finally:
                conn.close()

    # --- Grassroots Scored Matches ---
    def save_scored_match(self, record: Dict[str, Any]) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            conn = self._connect()
            try:
                existing = conn.execute(
                    "SELECT created_at FROM scored_matches WHERE match_id = ?",
                    (str(record["match_id"]),),
                ).fetchone()
                created_at = float(existing["created_at"]) if existing else float(record.get("created_at", now))
                conn.execute(
                    """
                    INSERT OR REPLACE INTO scored_matches
                    (match_id, format, team1, team2, venue, target, current_innings, status, actions_json, summary_json, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(record["match_id"]),
                        str(record.get("format", "T20")),
                        str(record.get("team1", "Team A")),
                        str(record.get("team2", "Team B")),
                        str(record.get("venue", "Academy Ground")),
                        int(record.get("target", 0) or 0),
                        int(record.get("current_innings", 1) or 1),
                        str(record.get("status", "IN_PROGRESS")),
                        json.dumps(record.get("actions", [])),
                        json.dumps(record.get("summary", {})),
                        created_at,
                        now,
                    ),
                )
                conn.commit()
                out = dict(record)
                out["created_at"] = created_at
                out["updated_at"] = now
                return out
            finally:
                conn.close()

    def get_scored_match(self, match_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM scored_matches WHERE match_id = ?",
                    (str(match_id),),
                ).fetchone()
                if not row:
                    return None
                return {
                    "match_id": row["match_id"],
                    "format": row["format"],
                    "team1": row["team1"],
                    "team2": row["team2"],
                    "venue": row["venue"],
                    "target": row["target"],
                    "current_innings": row["current_innings"],
                    "status": row["status"],
                    "actions": json.loads(row["actions_json"] or "[]"),
                    "summary": json.loads(row["summary_json"] or "{}"),
                    "created_at": row["created_at"],
                    "updated_at": row["updated_at"],
                }
            finally:
                conn.close()

    def list_scored_matches(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT match_id, format, team1, team2, venue, target, current_innings, status, actions_json, summary_json, created_at, updated_at FROM scored_matches ORDER BY updated_at DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
                out: List[Dict[str, Any]] = []
                for row in rows:
                    actions = json.loads(row["actions_json"] or "[]")
                    ball_count = sum(1 for a in actions if a.get("kind") == "BALL")
                    out.append({
                        "match_id": row["match_id"],
                        "format": row["format"],
                        "team1": row["team1"],
                        "team2": row["team2"],
                        "venue": row["venue"],
                        "target": row["target"],
                        "current_innings": row["current_innings"],
                        "status": row["status"],
                        "balls_recorded": ball_count,
                        "summary": json.loads(row["summary_json"] or "{}"),
                        "created_at": row["created_at"],
                        "updated_at": row["updated_at"],
                    })
                return out
            finally:
                conn.close()

    # --- Academy Branding & Portable Backup ---
    def get_academy_profile(self) -> Dict[str, Any]:
        default_profile = {
            "academy_name": "PitchIQ Academy Studio",
            "coach_name": "Head Coach",
            "city": "Local Ground",
            "contact": "",
        }
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT value_json FROM app_settings WHERE key = 'academy_profile'"
                ).fetchone()
                if not row:
                    return default_profile
                loaded = json.loads(row["value_json"] or "{}")
                out = dict(default_profile)
                out.update({k: str(v) for k, v in loaded.items() if v is not None})
                return out
            finally:
                conn.close()

    def save_academy_profile(self, profile: Dict[str, Any]) -> Dict[str, Any]:
        current = self.get_academy_profile()
        for k in ("academy_name", "coach_name", "city", "contact"):
            if k in profile and profile[k] is not None:
                current[k] = str(profile[k]).strip() or current[k]
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "INSERT OR REPLACE INTO app_settings (key, value_json, updated_at) VALUES (?, ?, ?)",
                    ("academy_profile", json.dumps(current), time.time()),
                )
                conn.commit()
                return current
            finally:
                conn.close()

    def export_academy_backup(self) -> Dict[str, Any]:
        profile = self.get_academy_profile()
        matches: List[Dict[str, Any]] = []
        for meta in self.list_scored_matches(limit=500):
            full = self.get_scored_match(meta["match_id"])
            if full:
                matches.append(full)
        return {
            "backup_version": "1.0",
            "exported_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "academy_profile": profile,
            "scored_matches": matches,
        }

    def restore_academy_backup(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(bundle, dict) or not isinstance(bundle.get("scored_matches"), list):
            raise ValueError("Invalid backup format: expected object containing 'scored_matches' list.")
        if isinstance(bundle.get("academy_profile"), dict):
            self.save_academy_profile(bundle["academy_profile"])
        restored = 0
        for rec in bundle["scored_matches"]:
            if isinstance(rec, dict) and rec.get("match_id"):
                self.save_scored_match(rec)
                restored += 1
        return {"restored_matches": restored, "matches_restored": restored, "academy_profile": self.get_academy_profile()}

    # --- Server-Managed Auth Sessions ---
    @staticmethod
    def _hash_session_token(token: str) -> str:
        return hashlib.sha256(token.encode("utf-8")).hexdigest()

    def create_auth_session(self, key_fingerprint: str, ttl_seconds: int = 28800) -> Dict[str, Any]:
        token = secrets.token_urlsafe(32)
        csrf_token = secrets.token_urlsafe(24)
        now = time.time()
        expires_at = now + max(60, int(ttl_seconds))
        sid_hash = self._hash_session_token(token)
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "INSERT INTO auth_sessions (session_id_hash, csrf_token, key_fingerprint, created_at, expires_at, revoked) VALUES (?, ?, ?, ?, ?, 0)",
                    (sid_hash, csrf_token, str(key_fingerprint), now, expires_at),
                )
                conn.commit()
            finally:
                conn.close()
        return {"session_token": token, "csrf_token": csrf_token, "expires_at": expires_at}

    def validate_auth_session(self, token: str) -> Optional[Dict[str, Any]]:
        if not token:
            return None
        sid_hash = self._hash_session_token(token)
        now = time.time()
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT csrf_token, key_fingerprint, created_at, expires_at, revoked FROM auth_sessions WHERE session_id_hash = ?",
                    (sid_hash,),
                ).fetchone()
                if not row:
                    return None
                csrf_token, fp, created_at, expires_at, revoked = row
                if int(revoked) != 0 or float(expires_at) <= now:
                    return None
                return {
                    "csrf_token": str(csrf_token),
                    "key_fingerprint": str(fp),
                    "created_at": float(created_at),
                    "expires_at": float(expires_at),
                }
            finally:
                conn.close()

    def revoke_auth_session(self, token: str) -> bool:
        if not token:
            return False
        sid_hash = self._hash_session_token(token)
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute("UPDATE auth_sessions SET revoked = 1 WHERE session_id_hash = ?", (sid_hash,))
                conn.commit()
                return cur.rowcount > 0
            finally:
                conn.close()

    def revoke_all_auth_sessions(self) -> int:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute("UPDATE auth_sessions SET revoked = 1 WHERE revoked = 0")
                conn.commit()
                return int(cur.rowcount or 0)
            finally:
                conn.close()


runtime_store = RuntimeStore()
