"""Append timing profiles for inference phases to profile.log."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

_PROFILE_LOCK = Lock()


def profile_log_path() -> Path:
    override = os.environ.get("GLLM_PROFILE_LOG")
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[2] / "profile.log"


def write_profile(event: str, **fields: object) -> dict[str, object]:
    record: dict[str, object] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": event,
        **fields,
    }
    try:
        path = profile_log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        with _PROFILE_LOCK, path.open("a", encoding="utf-8") as stream:
            stream.write(line)
    except OSError:
        pass
    return record
