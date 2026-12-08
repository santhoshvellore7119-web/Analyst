"""
Immutable Model Version Snapshots & One-Command Rollback Utility.
"""

import json
import os
import shutil
from datetime import datetime
from typing import Any, Dict, List, Optional

SAVED_DIR = os.path.join(os.path.dirname(__file__), "saved")
VERSIONS_DIR = os.path.join(SAVED_DIR, "versions")
CURRENT_FILE = os.path.join(SAVED_DIR, "current_version.txt")

TRACKED_FILES = [
    "ball_outcome_model.txt",
    "model_meta.json",
    "model_card.json",
    "player_priors.json",
    "format_registry.json",
]


def _read_current_version(versions_dir: str = VERSIONS_DIR, saved_dir: str = SAVED_DIR) -> Optional[str]:
    curr_path = os.path.join(saved_dir, "current_version.txt")
    if os.path.exists(curr_path):
        with open(curr_path, "r", encoding="utf-8") as f:
            val = f.read().strip()
            if val:
                return val
    return None


def list_versions(versions_dir: str = VERSIONS_DIR) -> List[str]:
    if not os.path.exists(versions_dir):
        return []
    dirs = [d for d in os.listdir(versions_dir) if os.path.isdir(os.path.join(versions_dir, d))]
    return sorted(dirs)


def snapshot_current_model(version_id: Optional[str] = None, saved_dir: str = SAVED_DIR, note: str = "") -> str:
    """Saves an immutable versioned snapshot of active model artifacts."""
    versions_dir = os.path.join(saved_dir, "versions")
    os.makedirs(versions_dir, exist_ok=True)
    if not version_id:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        existing = list_versions(versions_dir)
        version_id = f"v_{ts}_{len(existing) + 1:03d}"

    target_dir = os.path.join(versions_dir, version_id)
    os.makedirs(target_dir, exist_ok=True)
    copied: List[str] = []
    for fname in TRACKED_FILES:
        src = os.path.join(saved_dir, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(target_dir, fname))
            copied.append(fname)

    manifest = {
        "version_id": version_id,
        "created_at": datetime.now().isoformat(),
        "files": copied,
        "note": note,
    }
    with open(os.path.join(target_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    with open(os.path.join(saved_dir, "current_version.txt"), "w", encoding="utf-8") as f:
        f.write(version_id)
    return version_id


def rollback_model(target_version: Optional[str] = None, saved_dir: str = SAVED_DIR) -> Dict[str, Any]:
    """Rolls back active model artifacts to previous snapshot (or specified target_version)."""
    versions_dir = os.path.join(saved_dir, "versions")
    versions = list_versions(versions_dir)
    if not versions:
        return {"success": False, "error": "No model snapshots available for rollback."}

    current = _read_current_version(versions_dir, saved_dir)
    if target_version:
        chosen = target_version
        if chosen not in versions:
            return {"success": False, "error": f"Requested version '{chosen}' not found.", "available": versions}
    else:
        if current and current in versions:
            idx = versions.index(current)
            if idx == 0:
                return {"success": False, "error": f"Already on earliest snapshot '{current}'.", "available": versions}
            chosen = versions[idx - 1]
        elif len(versions) >= 2:
            chosen = versions[-2]
        else:
            chosen = versions[-1]

    src_dir = os.path.join(versions_dir, chosen)
    restored: List[str] = []
    for fname in TRACKED_FILES:
        src = os.path.join(src_dir, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(saved_dir, fname))
            restored.append(fname)

    with open(os.path.join(saved_dir, "current_version.txt"), "w", encoding="utf-8") as f:
        f.write(chosen)

    return {
        "success": True,
        "previous_version": current,
        "rolled_back_to": chosen,
        "restored_files": restored,
    }
