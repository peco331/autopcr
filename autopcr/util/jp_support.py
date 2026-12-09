"""Read-only JP database metadata helper for unit recognition and name lookup."""
from __future__ import annotations

import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set

from ..util.logger import instance as logging
from ..util.pcr_data import CHARA_NICKNAME


def _default_jp_db_candidates() -> List[Path]:
    candidates: List[Path] = []
    parents = Path(__file__).resolve().parents
    if len(parents) > 3:
        candidates.append(parents[3] / "kanna_note" / "resource" / "data" / "pcr_jp.db")
    candidates.append(Path("/HoshinoBot/hoshino/modules/kanna_note/resource/data/pcr_jp.db"))
    return list(dict.fromkeys(candidates))


@dataclass(frozen=True)
class _JpUnitSnapshot:
    db_path: Optional[str]
    mtime_ns: int
    unit_names: Dict[int, str]
    unlocked_units: Set[int]


_SNAPSHOT_LOCK = threading.Lock()
_CACHED_SNAPSHOT: Optional[_JpUnitSnapshot] = None
_LAST_CHECK_TS = 0.0
_CHECK_INTERVAL_SECONDS = 5.0


def _find_jp_db_path() -> Optional[Path]:
    env_path = os.getenv("AUTOPCR_JP_DB_PATH", "").strip()
    candidates = ([Path(env_path).expanduser()] if env_path else []) + _default_jp_db_candidates()
    for path in candidates:
        if path.is_file():
            return path
    return None


def _empty_snapshot() -> _JpUnitSnapshot:
    return _JpUnitSnapshot(db_path=None, mtime_ns=0, unit_names={}, unlocked_units=set())


def _read_jp_snapshot(db_path: Path, mtime_ns: int) -> _JpUnitSnapshot:
    uri = f"file:{db_path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    try:
        cur = conn.cursor()
        unit_names = {
            int(uid): str(uname or uid)
            for uid, uname in cur.execute(
                "SELECT unit_id, unit_name FROM unit_data WHERE unit_id BETWEEN 100000 AND 199999"
            )
        }
        unlocked_units = {
            int(row[0])
            for row in cur.execute(
                "SELECT unit_id FROM unlock_unit_condition WHERE unit_id BETWEEN 100000 AND 199999"
            )
        }
        return _JpUnitSnapshot(
            db_path=str(db_path),
            mtime_ns=mtime_ns,
            unit_names=unit_names,
            unlocked_units=unlocked_units,
        )
    except (sqlite3.Error, ValueError) as exc:
        logging.warning(f"读取日服库 {db_path} 失败，回退空列表: {exc}")
        return _empty_snapshot()
    finally:
        conn.close()


def _snapshot() -> _JpUnitSnapshot:
    global _CACHED_SNAPSHOT, _LAST_CHECK_TS
    now = time.monotonic()
    with _SNAPSHOT_LOCK:
        if _CACHED_SNAPSHOT is not None and now - _LAST_CHECK_TS < _CHECK_INTERVAL_SECONDS:
            return _CACHED_SNAPSHOT
        _LAST_CHECK_TS = now
        db_path = _find_jp_db_path()
        if db_path is None:
            if _CACHED_SNAPSHOT is None:
                _CACHED_SNAPSHOT = _empty_snapshot()
            return _CACHED_SNAPSHOT
        mtime_ns = db_path.stat().st_mtime_ns
        if (
            _CACHED_SNAPSHOT is not None
            and _CACHED_SNAPSHOT.db_path == str(db_path)
            and _CACHED_SNAPSHOT.mtime_ns == mtime_ns
        ):
            return _CACHED_SNAPSHOT
        _CACHED_SNAPSHOT = _read_jp_snapshot(db_path, mtime_ns)
        return _CACHED_SNAPSHOT


def _to_six_digit(unit_id: int) -> int:
    value = int(unit_id)
    return value if value > 100000 else value * 100 + 1


def jp_has_unit(unit_id: int) -> bool:
    return _to_six_digit(unit_id) in _snapshot().unlocked_units


def get_jp_unlocked_base_ids() -> List[int]:
    """Return all unlocked 4-digit JP unit base IDs sorted ascending."""
    return sorted({uid // 100 for uid in _snapshot().unlocked_units})


def resolve_unit_name(unit_id: int, *, prefer_jp: bool = False) -> str:
    """Resolve unit name via CHARA_NICKNAME -> CN/JP master DBs without breaking CN."""
    uid6 = _to_six_digit(unit_id)
    base = uid6 // 100
    if base in CHARA_NICKNAME:
        return CHARA_NICKNAME[base]
    snap = _snapshot()
    if prefer_jp and uid6 in snap.unit_names:
        return snap.unit_names[uid6]
    try:
        from ..db.database import db

        if db.dbmgr is not None:
            cn_name = db.get_unit_name(uid6)
            if not cn_name.startswith("未知角色("):
                return cn_name
    except Exception:
        pass
    if uid6 in snap.unit_names:
        return snap.unit_names[uid6]
    return f"未知角色({uid6})"
