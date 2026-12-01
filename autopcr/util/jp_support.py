"""Read-only JP database metadata, progression loader, and cross-server MZQ lock."""
from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from ..constants import CACHE_DIR
from ..util.logger import instance as logging
from ..util.pcr_data import CHARA_NICKNAME


DEFAULT_JP_TALENT_LEVEL = 1375
DEFAULT_JP_TALENT_NODES: Dict[int, int] = {950: 1}
DEFAULT_JP_MASTER_NODES: Dict[int, int] = {186: 1}
DEFAULT_JP_ROLE_MASTERY: Dict[int, Tuple[int, int]] = {
    group * 100 + slot: (10, 5)
    for group in range(101, 109)
    for slot in range(1, 5)
}
# CN uses shifted IDs for a few characters that already have earlier JP IDs.
CN_TO_JP_SHIFTED_BASE_IDS: Dict[int, int] = {
    1414: 1365,  # 静流(新年)
    1415: 1380,  # 薇欧莉特(伊邪那美)
    1416: 1389,  # 格蕾丝(兔女郎)
    1386: 1361,  # 樱
    1703: 1071,  # 姬塔
}
_JP_DB_CANDIDATES = (
    Path("/HoshinoBot/hoshino/modules/kanna_note/resource/data/pcr_jp.db"),
    Path("/volume2/docker/HoshinoBot/hoshino/modules/kanna_note/resource/data/pcr_jp.db"),
)


@dataclass(frozen=True)
class _JpSnapshot:
    db_path: Optional[str]
    mtime_ns: int
    talent_levels: Dict[int, int]
    talent_nodes: Dict[int, int]
    master_nodes: Dict[int, int]
    role_mastery: Dict[int, Tuple[int, int]]
    unit_names: Dict[int, str]
    search_widths: Dict[int, int]
    atk_types: Dict[int, int]
    unlocked_units: Set[int]
    role_talent: Dict[int, Tuple[int, int]]
    ex_equip_names: Dict[int, str]


_SNAPSHOT_LOCK = threading.Lock()
_CACHED_SNAPSHOT: Optional[_JpSnapshot] = None
_LAST_CHECK_TS = 0.0
_CHECK_INTERVAL_SECONDS = 5.0
JP_SEED_TEAMS_PATH = Path(CACHE_DIR).expanduser().resolve() / "jjc_server" / "jp_seed_teams.json"
_SEED_LOCK = threading.Lock()
_CACHED_SEEDS: Optional[Tuple[int, List[Tuple[int, ...]]]] = None


def get_shared_mzq_lock() -> asyncio.Lock:
    """Return a single event-loop lock shared by CN, JP, and arena MZQ callers."""
    loop = asyncio.get_running_loop()
    lock = getattr(loop, "_pcr_shared_mzq_lock", None)
    if lock is None:
        lock = asyncio.Lock()
        setattr(loop, "_pcr_shared_mzq_lock", lock)
    return lock


def _find_jp_db_path() -> Optional[Path]:
    env_path = os.getenv("AUTOPCR_JP_DB_PATH", "").strip()
    candidates = ([Path(env_path).expanduser()] if env_path else []) + list(_JP_DB_CANDIDATES)
    for path in candidates:
        if path.is_file():
            return path
    return None


def _default_snapshot() -> _JpSnapshot:
    return _JpSnapshot(
        db_path=None,
        mtime_ns=0,
        talent_levels={slot: DEFAULT_JP_TALENT_LEVEL for slot in range(1, 6)},
        talent_nodes=dict(DEFAULT_JP_TALENT_NODES),
        master_nodes=dict(DEFAULT_JP_MASTER_NODES),
        role_mastery={**DEFAULT_JP_ROLE_MASTERY, 99999: (10, 5)},
        unit_names={},
        search_widths={},
        atk_types={},
        unlocked_units=set(),
        role_talent={},
        ex_equip_names={},
    )


def _read_jp_snapshot(db_path: Path, mtime_ns: int) -> _JpSnapshot:
    fallback = _default_snapshot()
    uri = f"file:{db_path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    try:
        cur = conn.cursor()

        row = cur.execute("SELECT MAX(talent_level) FROM experience_talent_level").fetchone()
        max_tl = int(row[0]) if row and row[0] else DEFAULT_JP_TALENT_LEVEL
        talent_levels = {slot: max_tl for slot in range(1, 6)}

        # Each page's terminal sink fills earlier pages in ExpandTalentSkillLevels;
        # selecting the highest node_id preserves the terminal node's real max enhance count.
        row = cur.execute(
            """
            SELECT node_id,
                   (CASE WHEN enhance_level_id_1 > 0 THEN 1 ELSE 0 END)
                 + (CASE WHEN enhance_level_id_2 > 0 THEN 1 ELSE 0 END)
                 + (CASE WHEN enhance_level_id_3 > 0 THEN 1 ELSE 0 END)
                 + (CASE WHEN enhance_level_id_4 > 0 THEN 1 ELSE 0 END)
                 + (CASE WHEN enhance_level_id_5 > 0 THEN 1 ELSE 0 END)
            FROM talent_skill_node
            ORDER BY node_id DESC
            LIMIT 1
            """
        ).fetchone()
        talent_nodes = (
            {int(row[0]): max(1, int(row[1]))}
            if row and row[0]
            else dict(DEFAULT_JP_TALENT_NODES)
        )

        row = cur.execute(
            """
            SELECT node_id,
                   (CASE WHEN enhance_level_id_1 > 0 THEN 1 ELSE 0 END)
                 + (CASE WHEN enhance_level_id_2 > 0 THEN 1 ELSE 0 END)
                 + (CASE WHEN enhance_level_id_3 > 0 THEN 1 ELSE 0 END)
                 + (CASE WHEN enhance_level_id_4 > 0 THEN 1 ELSE 0 END)
                 + (CASE WHEN enhance_level_id_5 > 0 THEN 1 ELSE 0 END)
            FROM team_skill_node
            ORDER BY node_id DESC
            LIMIT 1
            """
        ).fetchone()
        master_nodes = (
            {int(row[0]): max(1, int(row[1]))}
            if row and row[0]
            else dict(DEFAULT_JP_MASTER_NODES)
        )

        rm_rows = cur.execute(
            """
            SELECT mastery_id, MAX(slot_level), MAX(enhance_level)
            FROM unit_role_mastery_level
            GROUP BY mastery_id
            """
        ).fetchall()
        role_mastery = (
            {int(mid): (int(s_lv), int(e_lv)) for mid, s_lv, e_lv in rm_rows}
            if rm_rows
            else dict(DEFAULT_JP_ROLE_MASTERY)
        )
        max_slot = max((v[0] for v in role_mastery.values()), default=10)
        max_enh = max((v[1] for v in role_mastery.values()), default=5)
        role_mastery.setdefault(99999, (max_slot, max_enh))

        unit_names: Dict[int, str] = {}
        search_widths: Dict[int, int] = {}
        atk_types: Dict[int, int] = {}
        for uid, uname, width, atk_type in cur.execute(
            "SELECT unit_id, unit_name, search_area_width, atk_type FROM unit_data WHERE unit_id BETWEEN 100000 AND 199999"
        ):
            uid_i = int(uid)
            unit_names[uid_i] = str(uname or uid_i)
            search_widths[uid_i] = int(width or 9999)
            atk_types[uid_i] = int(atk_type or 0)

        unlocked_units = {
            int(r[0])
            for r in cur.execute(
                "SELECT unit_id FROM unlock_unit_condition WHERE unit_id BETWEEN 100000 AND 199999"
            )
        }

        roles = {
            int(r[0]): int(r[1] or 0)
            for r in cur.execute("SELECT unit_id, unit_role_id FROM unit_role_data")
        }
        talents = {
            int(r[0]): int(r[1] or 0)
            for r in cur.execute("SELECT unit_id, talent_id FROM unit_talent")
        }
        role_talent = {
            uid: (roles.get(uid, 0), talents.get(uid, 0))
            for uid in (set(roles) | set(talents))
        }

        ex_equip_names: Dict[int, str] = {}
        try:
            for eid, ename in cur.execute(
                "SELECT ex_equipment_id, name FROM ex_equipment_data"
            ):
                ex_equip_names[int(eid)] = str(ename or eid)
        except sqlite3.OperationalError:
            ex_equip_names = {}

        return _JpSnapshot(
            db_path=str(db_path),
            mtime_ns=mtime_ns,
            talent_levels=talent_levels,
            talent_nodes=talent_nodes,
            master_nodes=master_nodes,
            role_mastery=role_mastery,
            unit_names=unit_names,
            search_widths=search_widths,
            atk_types=atk_types,
            unlocked_units=unlocked_units,
            role_talent=role_talent,
            ex_equip_names=ex_equip_names,
        )
    except (sqlite3.Error, ValueError) as exc:
        logging.warning(f"读取日服库 {db_path} 失败，沿用默认上限: {exc}")
        return fallback
    finally:
        conn.close()


def _snapshot() -> _JpSnapshot:
    global _CACHED_SNAPSHOT, _LAST_CHECK_TS
    now = time.monotonic()
    with _SNAPSHOT_LOCK:
        if _CACHED_SNAPSHOT is not None and now - _LAST_CHECK_TS < _CHECK_INTERVAL_SECONDS:
            return _CACHED_SNAPSHOT
        _LAST_CHECK_TS = now
        db_path = _find_jp_db_path()
        if db_path is None:
            if _CACHED_SNAPSHOT is None:
                _CACHED_SNAPSHOT = _default_snapshot()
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


def jp_progression_kwargs() -> dict:
    """Return full JP progression kwargs matching mzq-server-jp."""
    snap = _snapshot()
    return {
        "talent_skill_levels": dict(snap.talent_levels),
        "talent_skill_node_levels": dict(snap.talent_nodes),
        "master_skill_node_levels": dict(snap.master_nodes),
        "role_mastery": dict(snap.role_mastery)
        if snap.role_mastery
        else {**DEFAULT_JP_ROLE_MASTERY, 99999: (10, 5)},
        "talent_full_info": False,
    }


def canonicalize_jp_unit_id(unit_id: int) -> int:
    """Map CN-shifted unit IDs onto their unlocked JP equivalents, preserving format."""
    value = int(unit_id)
    if value > 100000:
        base = value // 100
        suffix = value % 100
        mapped = CN_TO_JP_SHIFTED_BASE_IDS.get(base, base)
        return mapped * 100 + suffix
    return CN_TO_JP_SHIFTED_BASE_IDS.get(value, value)


def _to_six_digit(unit_id: int) -> int:
    value = int(unit_id)
    return value if value > 100000 else value * 100 + 1


def is_jp_playable_unit(unit_id: int) -> bool:
    """Return True if unit_id is unlockable/playable on JP."""
    uid6 = _to_six_digit(canonicalize_jp_unit_id(unit_id))
    snap = _snapshot()
    if snap.unlocked_units:
        return uid6 in snap.unlocked_units
    return 100000 < uid6 < 190000 and (uid6 // 100) not in {1701, 1702}


def jp_has_unit(unit_id: int) -> bool:
    uid6 = _to_six_digit(unit_id)
    return uid6 in _snapshot().unlocked_units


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


def resolve_ex_equip_name(equip_id: int, *, prefer_jp: bool = False) -> str:
    snap = _snapshot()
    if prefer_jp and int(equip_id) in snap.ex_equip_names:
        return snap.ex_equip_names[int(equip_id)]
    try:
        from ..db.database import db
        if db.dbmgr is not None:
            cn_name = db.get_ex_equip_name(equip_id)
            if not cn_name.startswith("未知ex装备("):
                return cn_name
    except Exception:
        pass
    return snap.ex_equip_names.get(int(equip_id), f"未知ex装备({equip_id})")


def jp_get_role_talent(unit_id: int) -> Tuple[int, int]:
    uid6 = _to_six_digit(unit_id)
    base = uid6 // 100
    snap = _snapshot()
    for candidate in (uid6, base, base * 100 + 1):
        pair = snap.role_talent.get(candidate)
        if pair and (pair[0] > 0 or pair[1] > 0):
            return pair
    return 0, 0


def sort_units_with_jp_fallback(units: Sequence[int], *, prefer_jp: bool = False) -> List[int]:
    """Sort unit IDs front-to-back by search_area_width using CN/JP DBs."""
    snap = _snapshot()
    cn_unit_data: Dict[int, object] = {}
    try:
        from ..db.database import db
        if db.dbmgr is not None:
            cn_unit_data = db.unit_data
    except Exception:
        cn_unit_data = {}

    def width_key(uid: int) -> int:
        uid6 = _to_six_digit(uid)
        if prefer_jp:
            if uid6 in snap.search_widths:
                return snap.search_widths[uid6]
            if uid6 in cn_unit_data:
                return cn_unit_data[uid6].search_area_width
        else:
            if uid6 in cn_unit_data:
                return cn_unit_data[uid6].search_area_width
            if uid6 in snap.search_widths:
                return snap.search_widths[uid6]
        return 9999

    return sorted(list(units), key=width_key)


_CN_ONLY_SIX_DIGIT = {170101, 170201}


def build_jp_proxy_defenses(
    opponent: Sequence[int],
    vocab_ids: Set[int],
    max_variants: int = 2,
) -> Tuple[List[Tuple[int, ...]], Dict[int, int]]:
    """Replace out-of-vocab JP units with closest in-vocab JP stand-ins by role/atk/position."""
    opp6 = tuple(sorted(_to_six_digit(uid) for uid in opponent))
    missing = [uid for uid in opp6 if uid not in vocab_ids]
    if not missing:
        return [opp6], {}

    snap = _snapshot()
    pool = [
        uid
        for uid in vocab_ids
        if uid not in opp6
        and uid not in _CN_ONLY_SIX_DIGIT
        and (not snap.unlocked_units or uid in snap.unlocked_units)
    ]
    if len(pool) < len(missing):
        return [], {}

    def ranked_proxies(target: int) -> List[int]:
        t_width = snap.search_widths.get(target, 500)
        t_atk = snap.atk_types.get(target, 0)
        t_role = snap.role_talent.get(target, (0, 0))[0]

        def score(cand: int) -> Tuple[int, int]:
            c_width = snap.search_widths.get(cand, 500)
            c_atk = snap.atk_types.get(cand, 0)
            c_role = snap.role_talent.get(cand, (0, 0))[0]
            penalty = (
                (0 if t_role and c_role == t_role else 1000)
                + (0 if t_atk and c_atk == t_atk else 300)
                + abs(c_width - t_width)
            )
            return (penalty, -cand)

        return sorted(pool, key=score)

    ranked_by_missing = {m: ranked_proxies(m) for m in missing}
    used: Set[int] = set(opp6)
    primary_map: Dict[int, int] = {}
    for m in missing:
        choice = next((c for c in ranked_by_missing[m] if c not in used), None)
        if choice is None:
            return [], {}
        primary_map[m] = choice
        used.add(choice)

    variants: List[Tuple[int, ...]] = [
        tuple(sorted(primary_map.get(uid, uid) for uid in opp6))
    ]
    if max_variants >= 2 and len(missing) == 1:
        m = missing[0]
        alt = next(
            (c for c in ranked_by_missing[m] if c not in opp6 and c != primary_map[m]),
            None,
        )
        if alt is not None:
            variants.append(tuple(sorted(alt if uid == m else uid for uid in opp6)))
    return variants, primary_map


def load_jp_seed_teams(path: Optional[Path] = None) -> List[Tuple[int, ...]]:
    """Load editable JP attack seed teams (supports unit IDs or nicknames)."""
    global _CACHED_SEEDS
    target = path or JP_SEED_TEAMS_PATH
    if not target.is_file():
        return []
    mtime_ns = target.stat().st_mtime_ns
    with _SEED_LOCK:
        if path is None and _CACHED_SEEDS is not None and _CACHED_SEEDS[0] == mtime_ns:
            return list(_CACHED_SEEDS[1])

    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logging.warning(f"读取日服种子进攻池失败 {target}: {exc}")
        return []

    entries = raw.get("teams", []) if isinstance(raw, dict) else raw
    if not isinstance(entries, list):
        return []

    from .roster import roster

    parsed: List[Tuple[int, ...]] = []
    for entry in entries:
        unit_ids: List[int] = []
        if isinstance(entry, str):
            ids, unk = roster.parse_team(entry)
            if unk:
                continue
            unit_ids = ids
        elif isinstance(entry, list):
            ok = True
            for item in entry:
                if isinstance(item, int):
                    unit_ids.append(item)
                elif isinstance(item, str):
                    if item.strip().isdigit():
                        unit_ids.append(int(item.strip()))
                    else:
                        ids, unk = roster.parse_team(item)
                        if unk or len(ids) != 1:
                            ok = False
                            break
                        unit_ids.append(ids[0])
                else:
                    ok = False
                    break
            if not ok:
                continue
        else:
            continue

        mapped = [
            _to_six_digit(canonicalize_jp_unit_id(uid))
            for uid in unit_ids
        ]
        if len(mapped) != 5 or len(set(mapped)) != 5:
            continue
        if not all(is_jp_playable_unit(uid) for uid in mapped):
            continue
        parsed.append(tuple(sorted(mapped)))

    deduped = list(dict.fromkeys(parsed))
    if path is None:
        with _SEED_LOCK:
            _CACHED_SEEDS = (mtime_ns, deduped)
    return list(deduped)
