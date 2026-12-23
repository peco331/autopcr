"""
竞技场（JJC / PJJC）本地历史情报库（SQLite 增量持久化）。

职责：
  - 按 (account_key, arena_type, log_id) 增量去重沉淀对战记录（主动进攻 + 被刺防守），
    突破游戏服务端仅保留最近 ~20 条记录的窗口限制；
  - 沉淀排行榜前 50 名可见防阵快照（14 天滚动保留），供 PJJC 盲打环境池与对手历史回溯；
  - 提供时间指数衰减威胁池聚合、对手画像与双场战报统计摘要。

存储路径位于 CACHE_DIR/arena_intel/arena_intel.sqlite3（被 .gitignore 排除，不含账号凭据）。
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
import json
import math
import os
import sqlite3
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from ...constants import CACHE_DIR


DEFAULT_INTEL_DB_PATH = os.path.join(CACHE_DIR, "arena_intel", "arena_intel.sqlite3")


def norm_unit_id(uid: int) -> int:
    uid_int = int(uid)
    return uid_int if uid_int > 100000 else uid_int * 100 + 1


def canonical_team(units: Sequence[int]) -> List[int]:
    seen: Set[int] = set()
    out: List[int] = []
    for u in units:
        val = int(u or 0)
        if val <= 100:
            continue
        nu = norm_unit_id(val)
        if nu not in seen:
            seen.add(nu)
            out.append(nu)
    return sorted(out)


def team_key(units: Sequence[int]) -> Tuple[int, ...]:
    return tuple(canonical_team(units))


def is_my_win(
    win_or_lose: Optional[int],
    win_number: Optional[int] = None,
    lose_number: Optional[int] = None,
    round_results: Optional[Sequence[int]] = None,
) -> Optional[bool]:
    """
    判定该场战斗我方是否胜利。
    国服 PCR 协议中：
      - PJJC 列表同时提供 win_number / lose_number（最直观）与 win_or_lose（1=胜, 2=负）；
      - JJC 提供 win_or_lose（1=胜, 2=负）。
    """
    if win_number is not None and lose_number is not None:
        wn, ln = int(win_number), int(lose_number)
        if wn > 0 or ln > 0:
            return wn > ln
    if round_results:
        wins = sum(1 for x in round_results if int(x) == 1)
        losses = sum(1 for x in round_results if int(x) == 2)
        if wins > 0 or losses > 0:
            return wins > losses
    if win_or_lose is not None:
        v = int(win_or_lose)
        if v == 1:
            return True
        if v in (0, 2):
            return False
    return None


def extract_jjc_deck(units: Any) -> List[int]:
    if not units:
        return []
    raw = [int(getattr(u, "id", 0) or 0) for u in units][-5:]
    cleaned = [norm_unit_id(u) for u in raw if u > 100]
    return cleaned if len(cleaned) == 5 else cleaned


def extract_pjjc_deck_slots(deck: Any) -> List[Optional[List[int]]]:
    slots: List[Optional[List[int]]] = [None, None, None]
    if not deck:
        return slots
    for idx, attr in enumerate(("first", "second", "third")):
        team = getattr(deck, attr, None)
        if team and int(getattr(team[0], "id", 0) or 0) != 2:
            cleaned = [norm_unit_id(int(u.id)) for u in team if int(getattr(u, "id", 0) or 0) > 100][-5:]
            if cleaned:
                slots[idx] = cleaned
    return slots


def resolve_account_key(client: Any = None, parent: Any = None) -> str:
    if client is not None:
        data = getattr(client, "data", None)
        uid = getattr(data, "uid", None) if data is not None else None
        if uid:
            return str(int(uid))
    if parent is not None:
        for attr in ("token", "id", "alias"):
            val = getattr(parent, attr, None)
            if val:
                return str(val)
    return "default"


@dataclass
class BattleRecord:
    account_key: str
    arena_type: str  # "jjc" | "pjjc"
    log_id: int
    versus_time: int
    is_challenge: bool
    win_or_lose: Optional[int]
    win_number: Optional[int]
    lose_number: Optional[int]
    opp_viewer_id: int
    opp_name: str
    my_teams: List[List[int]] = field(default_factory=list)
    opp_teams: List[List[int]] = field(default_factory=list)
    round_results: Optional[List[int]] = None

    @property
    def my_win(self) -> Optional[bool]:
        return is_my_win(self.win_or_lose, self.win_number, self.lose_number, self.round_results)

    @property
    def is_defense_loss(self) -> bool:
        return (not self.is_challenge) and (self.my_win is False)

    @property
    def is_defense_win(self) -> bool:
        return (not self.is_challenge) and (self.my_win is True)


@dataclass
class ThreatPoolResult:
    mode_label: str
    single_threats: List[Tuple[List[int], float, Dict[str, Any]]]
    # PJJC 历史完整 3 队组（用于三局两胜真实对局回放）：[(teams, weight, meta), ...]
    pjjc_attack_groups: List[Tuple[List[List[int]], float, Dict[str, Any]]]
    matched_battles: int
    target_opp_name: Optional[str] = None
    target_opp_viewer_id: Optional[int] = None


class ArenaIntelStore:
    """竞技场历史对战与榜单快照 SQLite 情报库。"""

    def __init__(self, db_path: Optional[str] = None) -> None:
        self.db_path = db_path or DEFAULT_INTEL_DB_PATH
        self._lock = threading.RLock()
        self._initialized = False

    def _connect(self) -> sqlite3.Connection:
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        if not self._initialized:
            self._init_schema(conn)
            self._initialized = True
        return conn

    @staticmethod
    def _init_schema(conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS arena_battles (
                account_key TEXT NOT NULL,
                arena_type TEXT NOT NULL,
                log_id INTEGER NOT NULL,
                versus_time INTEGER NOT NULL,
                is_challenge INTEGER NOT NULL,
                win_or_lose INTEGER,
                win_number INTEGER,
                lose_number INTEGER,
                opp_viewer_id INTEGER NOT NULL,
                opp_name TEXT NOT NULL,
                my_teams_json TEXT NOT NULL,
                opp_teams_json TEXT NOT NULL,
                round_results_json TEXT,
                PRIMARY KEY (account_key, arena_type, log_id)
            );
            CREATE INDEX IF NOT EXISTS idx_arena_battles_acct_time
                ON arena_battles (account_key, arena_type, versus_time DESC);
            CREATE INDEX IF NOT EXISTS idx_arena_battles_opp
                ON arena_battles (account_key, arena_type, opp_viewer_id, versus_time DESC);

            CREATE TABLE IF NOT EXISTS rank_defenses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                arena_type TEXT NOT NULL,
                observed_at INTEGER NOT NULL,
                rank INTEGER NOT NULL,
                viewer_id INTEGER NOT NULL,
                user_name TEXT NOT NULL,
                teams_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_rank_defenses_type_time
                ON rank_defenses (arena_type, observed_at DESC);
            CREATE INDEX IF NOT EXISTS idx_rank_defenses_viewer
                ON rank_defenses (arena_type, viewer_id, observed_at DESC);
            """
        )
        conn.commit()

    def get_existing_log_ids(self, account_key: str, arena_type: str) -> Set[int]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT log_id FROM arena_battles WHERE account_key=? AND arena_type=?",
                    (str(account_key), str(arena_type)),
                ).fetchall()
                return {int(r[0]) for r in rows}
            finally:
                conn.close()

    def upsert_battles(self, records: Sequence[BattleRecord]) -> int:
        if not records:
            return 0
        with self._lock:
            conn = self._connect()
            try:
                existing = {
                    int(r[0])
                    for r in conn.execute(
                        "SELECT log_id FROM arena_battles WHERE account_key=? AND arena_type=?",
                        (records[0].account_key, records[0].arena_type),
                    ).fetchall()
                }
                inserted = 0
                for rec in records:
                    is_new = (rec.log_id not in existing)
                    conn.execute(
                        """
                        INSERT INTO arena_battles (
                            account_key, arena_type, log_id, versus_time,
                            is_challenge, win_or_lose, win_number, lose_number,
                            opp_viewer_id, opp_name, my_teams_json, opp_teams_json, round_results_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(account_key, arena_type, log_id) DO UPDATE SET
                            versus_time=excluded.versus_time,
                            is_challenge=excluded.is_challenge,
                            win_or_lose=COALESCE(excluded.win_or_lose, arena_battles.win_or_lose),
                            win_number=COALESCE(excluded.win_number, arena_battles.win_number),
                            lose_number=COALESCE(excluded.lose_number, arena_battles.lose_number),
                            opp_viewer_id=excluded.opp_viewer_id,
                            opp_name=CASE WHEN excluded.opp_name != '' THEN excluded.opp_name ELSE arena_battles.opp_name END,
                            my_teams_json=excluded.my_teams_json,
                            opp_teams_json=excluded.opp_teams_json,
                            round_results_json=COALESCE(excluded.round_results_json, arena_battles.round_results_json)
                        """,
                        (
                            str(rec.account_key),
                            str(rec.arena_type),
                            int(rec.log_id),
                            int(rec.versus_time),
                            1 if rec.is_challenge else 0,
                            int(rec.win_or_lose) if rec.win_or_lose is not None else None,
                            int(rec.win_number) if rec.win_number is not None else None,
                            int(rec.lose_number) if rec.lose_number is not None else None,
                            int(rec.opp_viewer_id),
                            str(rec.opp_name or ""),
                            json.dumps(rec.my_teams, ensure_ascii=False),
                            json.dumps(rec.opp_teams, ensure_ascii=False),
                            json.dumps(rec.round_results, ensure_ascii=False)
                            if rec.round_results is not None
                            else None,
                        ),
                    )
                    if is_new:
                        inserted += 1
                        existing.add(rec.log_id)
                conn.commit()
                return inserted
            finally:
                conn.close()

    def record_rank_defenses(
        self,
        arena_type: str,
        entries: Sequence[Tuple[int, int, str, List[Optional[List[int]]]]],
        *,
        observed_at: Optional[int] = None,
        retention_days: int = 14,
    ) -> int:
        """
        记录一批排行榜可见防守阵容快照，并按 retention_days 滚动清理过期数据。
        entries: [(rank, viewer_id, user_name, teams_slots), ...]
        """
        if not entries:
            return 0
        ts = int(observed_at if observed_at is not None else time.time())
        cutoff = ts - max(1, int(retention_days)) * 86400
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "DELETE FROM rank_defenses WHERE arena_type=? AND observed_at < ?",
                    (str(arena_type), cutoff),
                )
                count = 0
                for rank, viewer_id, user_name, slots in entries:
                    if not slots or not any(slots):
                        continue
                    norm_slots = [
                        [norm_unit_id(u) for u in t if int(u or 0) > 100][-5:] if t else None
                        for t in slots
                    ]
                    if not any(norm_slots):
                        continue
                    conn.execute(
                        """
                        INSERT INTO rank_defenses (
                            arena_type, observed_at, rank, viewer_id, user_name, teams_json
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            str(arena_type),
                            ts,
                            int(rank),
                            int(viewer_id),
                            str(user_name or ""),
                            json.dumps(norm_slots, ensure_ascii=False),
                        ),
                    )
                    count += 1
                conn.commit()
                return count
            finally:
                conn.close()

    @staticmethod
    def _row_to_battle(row: sqlite3.Row) -> BattleRecord:
        try:
            my_teams = json.loads(row["my_teams_json"]) or []
        except Exception:
            my_teams = []
        try:
            opp_teams = json.loads(row["opp_teams_json"]) or []
        except Exception:
            opp_teams = []
        round_results = None
        if row["round_results_json"]:
            try:
                round_results = json.loads(row["round_results_json"])
            except Exception:
                round_results = None
        return BattleRecord(
            account_key=str(row["account_key"]),
            arena_type=str(row["arena_type"]),
            log_id=int(row["log_id"]),
            versus_time=int(row["versus_time"]),
            is_challenge=bool(row["is_challenge"]),
            win_or_lose=int(row["win_or_lose"]) if row["win_or_lose"] is not None else None,
            win_number=int(row["win_number"]) if row["win_number"] is not None else None,
            lose_number=int(row["lose_number"]) if row["lose_number"] is not None else None,
            opp_viewer_id=int(row["opp_viewer_id"]),
            opp_name=str(row["opp_name"] or ""),
            my_teams=my_teams,
            opp_teams=opp_teams,
            round_results=round_results,
        )

    def query_battles(
        self,
        account_key: str,
        arena_type: str,
        *,
        days: Optional[int] = None,
        is_challenge: Optional[bool] = None,
        opp_viewer_id: Optional[int] = None,
        opp_name_query: Optional[str] = None,
        limit: int = 200,
        now_ts: Optional[int] = None,
    ) -> List[BattleRecord]:
        clauses = ["account_key=?", "arena_type=?"]
        params: List[Any] = [str(account_key), str(arena_type)]
        if days is not None and days > 0:
            now_v = int(now_ts if now_ts is not None else time.time())
            clauses.append("versus_time >= ?")
            params.append(now_v - int(days) * 86400)
        if is_challenge is not None:
            clauses.append("is_challenge=?")
            params.append(1 if is_challenge else 0)
        if opp_viewer_id is not None:
            clauses.append("opp_viewer_id=?")
            params.append(int(opp_viewer_id))
        if opp_name_query:
            clauses.append("LOWER(opp_name) LIKE ?")
            params.append(f"%{opp_name_query.strip().lower()}%")

        sql = (
            f"SELECT * FROM arena_battles WHERE {' AND '.join(clauses)} "
            f"ORDER BY versus_time DESC, log_id DESC LIMIT ?"
        )
        params.append(max(1, int(limit)))

        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(sql, params).fetchall()
                return [self._row_to_battle(r) for r in rows]
            finally:
                conn.close()

    async def sync_jjc_history(
        self,
        client: Any,
        account_key: str,
        *,
        max_detail_fetch: int = 20,
    ) -> Tuple[int, List[BattleRecord]]:
        """增量同步 JJC 对战记录至本地情报库，返回 (新增条数, 当前最新列表)。"""
        resp = await client.get_arena_history()
        history_list = list(getattr(resp, "versus_result_list", None) or [])
        if not history_list:
            return 0, self.query_battles(account_key, "jjc", limit=20)

        existing_ids = self.get_existing_log_ids(account_key, "jjc")
        to_insert: List[BattleRecord] = []
        fetched = 0

        for item in history_list:
            log_id = int(getattr(item, "log_id", 0) or 0)
            if not log_id or log_id in existing_ids:
                continue
            if fetched >= max_detail_fetch:
                break
            detail_resp = await client.get_arena_history_detail(log_id)
            detail = getattr(detail_resp, "versus_result_detail", None)
            fetched += 1
            if not detail:
                continue
            opp = getattr(item, "opponent_user", None)
            opp_vid = int(getattr(opp, "viewer_id", 0) or 0)
            opp_name = str(getattr(opp, "user_name", None) or getattr(detail, "vs_user_name", None) or "")
            my_team = extract_jjc_deck(getattr(detail, "user_arena_deck", None))
            opp_team = extract_jjc_deck(getattr(detail, "vs_user_arena_deck", None))
            wol = getattr(detail, "win_or_lose", None)
            if wol is None:
                wol = getattr(item, "win_or_lose", None)
            to_insert.append(
                BattleRecord(
                    account_key=str(account_key),
                    arena_type="jjc",
                    log_id=log_id,
                    versus_time=int(getattr(item, "versus_time", 0) or 0),
                    is_challenge=bool(getattr(detail, "is_challenge", 0)),
                    win_or_lose=int(wol) if wol is not None else None,
                    win_number=None,
                    lose_number=None,
                    opp_viewer_id=opp_vid,
                    opp_name=opp_name,
                    my_teams=[my_team] if my_team else [],
                    opp_teams=[opp_team] if opp_team else [],
                    round_results=None,
                )
            )

        inserted = self.upsert_battles(to_insert) if to_insert else 0
        return inserted, self.query_battles(account_key, "jjc", limit=max(20, len(history_list)))

    async def sync_pjjc_history(
        self,
        client: Any,
        account_key: str,
        *,
        max_detail_fetch: int = 20,
    ) -> Tuple[int, List[BattleRecord]]:
        """增量同步 PJJC 对战记录至本地情报库，返回 (新增条数, 当前最新列表)。"""
        resp = await client.get_grand_arena_history()
        history_list = list(getattr(resp, "grand_arena_history_list", None) or [])
        if not history_list:
            return 0, self.query_battles(account_key, "pjjc", limit=20)

        existing_ids = self.get_existing_log_ids(account_key, "pjjc")
        to_insert: List[BattleRecord] = []
        fetched = 0

        for item in history_list:
            log_id = int(getattr(item, "log_id", 0) or 0)
            if not log_id or log_id in existing_ids:
                continue
            if fetched >= max_detail_fetch:
                break
            detail_resp = await client.get_grand_arena_history_detail(log_id)
            detail = getattr(detail_resp, "grand_arena_history_detail", None)
            fetched += 1
            if not detail:
                continue
            opp = getattr(item, "opponent_user", None)
            opp_vid = int(
                getattr(opp, "viewer_id", 0)
                or getattr(detail, "vs_user_viewer_id", 0)
                or 0
            )
            opp_name = str(
                getattr(opp, "user_name", None)
                or getattr(detail, "vs_user_name", None)
                or ""
            )
            my_slots = extract_pjjc_deck_slots(getattr(detail, "user_grand_arena_deck", None))
            opp_slots = extract_pjjc_deck_slots(getattr(detail, "vs_user_grand_arena_deck", None))
            my_teams = [t for t in my_slots if t]
            opp_teams = [t for t in opp_slots if t]
            round_res = getattr(detail, "win_or_lose", None)
            round_res_list = [int(x) for x in round_res] if isinstance(round_res, list) else None
            is_chal = (
                bool(getattr(detail, "is_challenge", 0))
                if getattr(detail, "is_challenge", None) is not None
                else bool(getattr(item, "is_challenge", 0))
            )
            wol = getattr(item, "win_or_lose", None)
            wn = getattr(item, "win_number", None)
            ln = getattr(item, "lose_number", None)
            to_insert.append(
                BattleRecord(
                    account_key=str(account_key),
                    arena_type="pjjc",
                    log_id=log_id,
                    versus_time=int(getattr(item, "versus_time", 0) or 0),
                    is_challenge=is_chal,
                    win_or_lose=int(wol) if wol is not None else None,
                    win_number=int(wn) if wn is not None else None,
                    lose_number=int(ln) if ln is not None else None,
                    opp_viewer_id=opp_vid,
                    opp_name=opp_name,
                    my_teams=my_teams,
                    opp_teams=opp_teams,
                    round_results=round_res_list,
                )
            )

        inserted = self.upsert_battles(to_insert) if to_insert else 0
        return inserted, self.query_battles(account_key, "pjjc", limit=max(20, len(history_list)))

    def get_opponent_latest_defenses(
        self,
        arena_type: str,
        *,
        account_key: Optional[str] = None,
        viewer_id: Optional[int] = None,
        user_name_query: Optional[str] = None,
        days: int = 14,
        now_ts: Optional[int] = None,
    ) -> Tuple[List[Optional[List[int]]], List[List[int]]]:
        """
        汇总某对手近 N 天已知的防守阵容：
          1) rank_defenses 快照（带槽位信息）
          2) arena_battles 中我方主动进攻 (is_challenge=1) 留下的对手防守队
        返回 (slot_merged_defenses, unique_5unit_defense_teams)
        """
        now_v = int(now_ts if now_ts is not None else time.time())
        cutoff = now_v - max(1, int(days)) * 86400
        slot_count = 3 if arena_type == "pjjc" else 1
        merged_slots: List[Optional[List[int]]] = [None] * slot_count
        seen_keys: Set[Tuple[int, ...]] = set()
        unique_teams: List[List[int]] = []

        def _add_team(team: Optional[Sequence[int]], slot_idx: Optional[int] = None) -> None:
            if not team:
                return
            norm = [norm_unit_id(u) for u in team if int(u or 0) > 100][-5:]
            if len(norm) != 5:
                return
            if slot_idx is not None and 0 <= slot_idx < slot_count and merged_slots[slot_idx] is None:
                merged_slots[slot_idx] = norm
            k = tuple(sorted(norm))
            if k not in seen_keys:
                seen_keys.add(k)
                unique_teams.append(norm)

        with self._lock:
            conn = self._connect()
            try:
                # 1. rank_defenses
                r_clauses = ["arena_type=?", "observed_at >= ?"]
                r_params: List[Any] = [str(arena_type), cutoff]
                if viewer_id is not None:
                    r_clauses.append("viewer_id=?")
                    r_params.append(int(viewer_id))
                elif user_name_query:
                    r_clauses.append("LOWER(user_name) LIKE ?")
                    r_params.append(f"%{user_name_query.strip().lower()}%")
                else:
                    return merged_slots, unique_teams

                rows = conn.execute(
                    f"SELECT teams_json FROM rank_defenses WHERE {' AND '.join(r_clauses)} "
                    f"ORDER BY observed_at DESC LIMIT 30",
                    r_params,
                ).fetchall()
                for row in rows:
                    try:
                        slots = json.loads(row["teams_json"]) or []
                    except Exception:
                        continue
                    for idx, team in enumerate(slots[:slot_count]):
                        _add_team(team, idx)

                # 2. arena_battles (is_challenge=1 -> opp_teams 为对手当时防守队)
                b_clauses = ["arena_type=?", "is_challenge=1", "versus_time >= ?"]
                b_params: List[Any] = [str(arena_type), cutoff]
                if account_key:
                    b_clauses.append("account_key=?")
                    b_params.append(str(account_key))
                if viewer_id is not None:
                    b_clauses.append("opp_viewer_id=?")
                    b_params.append(int(viewer_id))
                elif user_name_query:
                    b_clauses.append("LOWER(opp_name) LIKE ?")
                    b_params.append(f"%{user_name_query.strip().lower()}%")

                b_rows = conn.execute(
                    f"SELECT opp_teams_json FROM arena_battles WHERE {' AND '.join(b_clauses)} "
                    f"ORDER BY versus_time DESC LIMIT 20",
                    b_params,
                ).fetchall()
                for row in b_rows:
                    try:
                        teams = json.loads(row["opp_teams_json"]) or []
                    except Exception:
                        continue
                    for idx, team in enumerate(teams[:slot_count]):
                        _add_team(team, idx if len(teams) == slot_count else None)
            finally:
                conn.close()

        return merged_slots, unique_teams

    def get_recent_rank_defense_teams(
        self,
        arena_type: str,
        *,
        days: int = 7,
        limit: int = 16,
        now_ts: Optional[int] = None,
    ) -> List[Tuple[List[int], int]]:
        """统计本区前 50 名快照中近 N 天高频完整 5 人防守单队（按玩家去重计数）。"""
        now_v = int(now_ts if now_ts is not None else time.time())
        cutoff = now_v - max(1, int(days)) * 86400
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT viewer_id, teams_json
                    FROM rank_defenses
                    WHERE arena_type=? AND observed_at >= ?
                    ORDER BY observed_at DESC
                    """,
                    (str(arena_type), cutoff),
                ).fetchall()
            finally:
                conn.close()

        # 每个玩家按最新快照取一次，避免高频透视重复放大单人权重
        latest_by_viewer: Dict[int, List[Optional[List[int]]]] = {}
        for row in rows:
            vid = int(row["viewer_id"])
            if vid in latest_by_viewer:
                continue
            try:
                latest_by_viewer[vid] = json.loads(row["teams_json"]) or []
            except Exception:
                continue

        counter: Counter = Counter()
        rep_team: Dict[Tuple[int, ...], List[int]] = {}
        for slots in latest_by_viewer.values():
            seen_for_user: Set[Tuple[int, ...]] = set()
            for team in slots:
                if not team or len(team) != 5:
                    continue
                norm = [norm_unit_id(u) for u in team]
                k = tuple(sorted(norm))
                if k not in seen_for_user:
                    seen_for_user.add(k)
                    counter[k] += 1
                    rep_team.setdefault(k, norm)

        return [(rep_team[k], int(cnt)) for k, cnt in counter.most_common(max(1, int(limit)))]

    def get_recent_opponent_defense_teams(
        self,
        account_key: str,
        arena_type: str,
        *,
        days: int = 7,
        limit: int = 16,
        now_ts: Optional[int] = None,
    ) -> List[Tuple[List[int], int]]:
        """统计近 N 天我方主动进攻中实际遇到过的高频防守单队。"""
        battles = self.query_battles(
            account_key,
            arena_type,
            days=days,
            is_challenge=True,
            limit=200,
            now_ts=now_ts,
        )
        counter: Counter = Counter()
        rep_team: Dict[Tuple[int, ...], List[int]] = {}
        for b in battles:
            for team in b.opp_teams:
                if len(team) != 5:
                    continue
                norm = [norm_unit_id(u) for u in team]
                k = tuple(sorted(norm))
                counter[k] += 1
                rep_team.setdefault(k, norm)
        return [(rep_team[k], int(cnt)) for k, cnt in counter.most_common(max(1, int(limit)))]

    def get_my_successful_defenses(
        self,
        account_key: str,
        arena_type: str,
        *,
        days: int = 14,
        limit: int = 12,
        now_ts: Optional[int] = None,
    ) -> List[List[int]]:
        """提取情报库中我方近 N 天成功守住过的 5 人防守单队（供配防候选池复用）。"""
        def_battles = self.query_battles(
            account_key,
            arena_type,
            days=days,
            is_challenge=False,
            limit=200,
            now_ts=now_ts,
        )
        score_map: Counter = Counter()
        rep_team: Dict[Tuple[int, ...], List[int]] = {}
        for b in def_battles:
            if arena_type == "jjc":
                if b.my_win is True and b.my_teams and len(b.my_teams[0]) == 5:
                    norm = [norm_unit_id(u) for u in b.my_teams[0]]
                    k = tuple(sorted(norm))
                    score_map[k] += 1
                    rep_team.setdefault(k, norm)
            else:
                if b.round_results and len(b.round_results) == len(b.my_teams):
                    for idx, team in enumerate(b.my_teams):
                        if len(team) == 5 and int(b.round_results[idx]) == 1:
                            norm = [norm_unit_id(u) for u in team]
                            k = tuple(sorted(norm))
                            score_map[k] += 1
                            rep_team.setdefault(k, norm)
                elif b.my_win is True:
                    for team in b.my_teams:
                        if len(team) == 5:
                            norm = [norm_unit_id(u) for u in team]
                            k = tuple(sorted(norm))
                            score_map[k] += 1
                            rep_team.setdefault(k, norm)
        return [rep_team[k] for k, _ in score_map.most_common(max(1, int(limit)))]

    def aggregate_defense_threats(
        self,
        account_key: str,
        arena_type: str,
        *,
        mode: str = "global",  # "single" | "opponent" | "global"
        days: int = 7,
        history_index: Optional[int] = None,  # 1-based index among defense battles when mode=="single"
        opp_query: Optional[str] = None,
        half_life_days: float = 5.0,
        max_single_threats: int = 8,
        now_ts: Optional[int] = None,
    ) -> ThreatPoolResult:
        """
        聚合被刺来犯进攻队威胁池（带时间指数衰减 w = 0.5^(dt/half_life) 与突破 1.5x 加权）。
        """
        now_v = int(now_ts if now_ts is not None else time.time())

        def _decay_weight(ts: int, broke_through: bool) -> float:
            dt_days = max(0.0, (now_v - int(ts)) / 86400.0)
            w = math.pow(0.5, dt_days / max(0.5, float(half_life_days)))
            if broke_through:
                w *= 1.5
            return w

        if mode == "single":
            def_battles = self.query_battles(
                account_key, arena_type, is_challenge=False, limit=50, now_ts=now_v
            )
            idx = max(1, int(history_index or 1))
            if len(def_battles) < idx:
                return ThreatPoolResult(
                    mode_label=f"单次被刺(第{idx}条)",
                    single_threats=[],
                    pjjc_attack_groups=[],
                    matched_battles=0,
                )
            anchor = def_battles[idx - 1]
            # 同时聚合该对手近 14 天其他来犯记录作为辅助权重
            opp_hist = self.query_battles(
                account_key,
                arena_type,
                days=14,
                is_challenge=False,
                opp_viewer_id=anchor.opp_viewer_id if anchor.opp_viewer_id else None,
                opp_name_query=None if anchor.opp_viewer_id else anchor.opp_name,
                limit=30,
                now_ts=now_v,
            )
            other_hist = [b for b in opp_hist if b.log_id != anchor.log_id]

            single_weights: Dict[Tuple[int, ...], float] = defaultdict(float)
            single_rep: Dict[Tuple[int, ...], List[int]] = {}
            single_meta: Dict[Tuple[int, ...], Dict[str, Any]] = {}

            # 主锚定场次占 0.7，历史其他场次合计占 0.3（若无历史其他场次则锚定占 1.0）
            anchor_valid = [t for t in anchor.opp_teams if len(t) == 5]
            anchor_share = 0.7 if other_hist else 1.0
            for t in anchor_valid:
                norm = [norm_unit_id(u) for u in t]
                k = tuple(sorted(norm))
                single_weights[k] += anchor_share / max(1, len(anchor_valid))
                single_rep.setdefault(k, norm)
                single_meta.setdefault(k, {"hits": 0, "breaks": 0, "sources": set()})
                single_meta[k]["hits"] += 1
                if anchor.is_defense_loss:
                    single_meta[k]["breaks"] += 1
                if anchor.opp_name:
                    single_meta[k]["sources"].add(anchor.opp_name)

            if other_hist:
                raw_other: Dict[Tuple[int, ...], float] = defaultdict(float)
                for b in other_hist:
                    w = _decay_weight(b.versus_time, b.is_defense_loss)
                    for t in b.opp_teams:
                        if len(t) != 5:
                            continue
                        norm = [norm_unit_id(u) for u in t]
                        k = tuple(sorted(norm))
                        raw_other[k] += w
                        single_rep.setdefault(k, norm)
                        single_meta.setdefault(k, {"hits": 0, "breaks": 0, "sources": set()})
                        single_meta[k]["hits"] += 1
                        if b.is_defense_loss:
                            single_meta[k]["breaks"] += 1
                        if b.opp_name:
                            single_meta[k]["sources"].add(b.opp_name)
                total_other = sum(raw_other.values())
                if total_other > 0:
                    for k, val in raw_other.items():
                        single_weights[k] += 0.3 * (val / total_other)

            pjjc_groups: List[Tuple[List[List[int]], float, Dict[str, Any]]] = []
            if arena_type == "pjjc":
                if len(anchor_valid) >= 2:
                    pjjc_groups.append(
                        (
                            [[norm_unit_id(u) for u in t] for t in anchor_valid[:3]],
                            anchor_share,
                            {"opp_name": anchor.opp_name, "log_id": anchor.log_id, "is_anchor": True},
                        )
                    )
                if other_hist:
                    other_groups_raw: List[Tuple[List[List[int]], float, Dict[str, Any]]] = []
                    for b in other_hist:
                        vt = [[norm_unit_id(u) for u in t] for t in b.opp_teams if len(t) == 5][:3]
                        if len(vt) >= 2:
                            other_groups_raw.append(
                                (
                                    vt,
                                    _decay_weight(b.versus_time, b.is_defense_loss),
                                    {"opp_name": b.opp_name, "log_id": b.log_id, "is_anchor": False},
                                )
                            )
                    total_og = sum(w for _, w, _ in other_groups_raw)
                    if total_og > 0:
                        for vt, w, meta in other_groups_raw[:5]:
                            pjjc_groups.append((vt, 0.3 * (w / total_og), meta))

            ranked_single = sorted(single_weights.items(), key=lambda kv: -kv[1])[:max_single_threats]
            total_sw = sum(w for _, w in ranked_single) or 1.0
            single_out = [
                (
                    single_rep[k],
                    w / total_sw,
                    {
                        "hits": single_meta[k]["hits"],
                        "breaks": single_meta[k]["breaks"],
                        "sources": sorted(single_meta[k]["sources"]),
                    },
                )
                for k, w in ranked_single
            ]
            return ThreatPoolResult(
                mode_label=f"单次被刺反制({anchor.opp_name or anchor.opp_viewer_id})",
                single_threats=single_out,
                pjjc_attack_groups=pjjc_groups,
                matched_battles=1 + len(other_hist),
                target_opp_name=anchor.opp_name,
                target_opp_viewer_id=anchor.opp_viewer_id,
            )

        # mode == "opponent" or "global"
        opp_vid: Optional[int] = None
        opp_name_q: Optional[str] = None
        query_days = 14 if mode == "opponent" else max(1, int(days))
        if mode == "opponent" and opp_query:
            q = opp_query.strip()
            if q.isdigit() and len(q) >= 8:
                opp_vid = int(q)
            else:
                opp_name_q = q

        battles = self.query_battles(
            account_key,
            arena_type,
            days=query_days,
            is_challenge=False,
            opp_viewer_id=opp_vid,
            opp_name_query=opp_name_q,
            limit=200,
            now_ts=now_v,
        )

        label = (
            f"死对头针对({opp_query}, 近{query_days}天)"
            if mode == "opponent"
            else f"全局历史统计(近{query_days}天)"
        )
        if not battles:
            return ThreatPoolResult(
                mode_label=label,
                single_threats=[],
                pjjc_attack_groups=[],
                matched_battles=0,
            )

        single_weights = defaultdict(float)
        single_rep = {}
        single_meta = {}
        group_weights: Dict[Tuple[Tuple[int, ...], ...], float] = defaultdict(float)
        group_rep: Dict[Tuple[Tuple[int, ...], ...], List[List[int]]] = {}
        group_meta: Dict[Tuple[Tuple[int, ...], ...], Dict[str, Any]] = {}

        for b in battles:
            w = _decay_weight(b.versus_time, b.is_defense_loss)
            valid_teams = [[norm_unit_id(u) for u in t] for t in b.opp_teams if len(t) == 5]
            for idx_t, norm in enumerate(valid_teams):
                k = tuple(sorted(norm))
                # PJJC 按单回合突破情况细化加权
                team_broke = b.is_defense_loss
                if arena_type == "pjjc" and b.round_results and idx_t < len(b.round_results):
                    team_broke = int(b.round_results[idx_t]) == 2
                tw = _decay_weight(b.versus_time, team_broke)
                single_weights[k] += tw
                single_rep.setdefault(k, norm)
                single_meta.setdefault(k, {"hits": 0, "breaks": 0, "sources": set()})
                single_meta[k]["hits"] += 1
                if team_broke:
                    single_meta[k]["breaks"] += 1
                if b.opp_name:
                    single_meta[k]["sources"].add(b.opp_name)

            if arena_type == "pjjc" and len(valid_teams) >= 2:
                g_key = tuple(sorted(tuple(sorted(t)) for t in valid_teams[:3]))
                group_weights[g_key] += w
                group_rep.setdefault(g_key, valid_teams[:3])
                group_meta.setdefault(g_key, {"hits": 0, "breaks": 0, "opps": set()})
                group_meta[g_key]["hits"] += 1
                if b.is_defense_loss:
                    group_meta[g_key]["breaks"] += 1
                if b.opp_name:
                    group_meta[g_key]["opps"].add(b.opp_name)

        ranked_single = sorted(single_weights.items(), key=lambda kv: -kv[1])[:max_single_threats]
        total_sw = sum(w for _, w in ranked_single) or 1.0
        single_out = [
            (
                single_rep[k],
                w / total_sw,
                {
                    "hits": single_meta[k]["hits"],
                    "breaks": single_meta[k]["breaks"],
                    "sources": sorted(single_meta[k]["sources"]),
                },
            )
            for k, w in ranked_single
        ]

        ranked_groups = sorted(group_weights.items(), key=lambda kv: -kv[1])[:12]
        total_gw = sum(w for _, w in ranked_groups) or 1.0
        pjjc_groups_out = [
            (
                group_rep[gk],
                w / total_gw,
                {
                    "hits": group_meta[gk]["hits"],
                    "breaks": group_meta[gk]["breaks"],
                    "opps": sorted(group_meta[gk]["opps"]),
                },
            )
            for gk, w in ranked_groups
        ]

        target_name = battles[0].opp_name if mode == "opponent" else None
        target_vid = battles[0].opp_viewer_id if mode == "opponent" else None
        return ThreatPoolResult(
            mode_label=label,
            single_threats=single_out,
            pjjc_attack_groups=pjjc_groups_out,
            matched_battles=len(battles),
            target_opp_name=target_name,
            target_opp_viewer_id=target_vid,
        )

    def build_stats_summary(
        self,
        account_key: str,
        arena_type: str,
        *,
        days: int = 7,
        now_ts: Optional[int] = None,
    ) -> Dict[str, Any]:
        """生成 #jjc战报统计 / #pjjc战报统计 结构化摘要。"""
        battles = self.query_battles(
            account_key, arena_type, days=days, limit=500, now_ts=now_ts
        )
        def_battles = [b for b in battles if not b.is_challenge]
        atk_battles = [b for b in battles if b.is_challenge]

        def_wins = sum(1 for b in def_battles if b.my_win is True)
        def_losses = sum(1 for b in def_battles if b.my_win is False)
        atk_wins = sum(1 for b in atk_battles if b.my_win is True)
        atk_losses = sum(1 for b in atk_battles if b.my_win is False)

        # 高频来犯对手 Top 5
        opp_stats: Dict[int, Dict[str, Any]] = {}
        for b in def_battles:
            vid = b.opp_viewer_id
            st = opp_stats.setdefault(
                vid,
                {
                    "viewer_id": vid,
                    "name": b.opp_name or str(vid),
                    "total": 0,
                    "broke": 0,
                    "defended": 0,
                    "last_ts": b.versus_time,
                },
            )
            st["total"] += 1
            if b.my_win is False:
                st["broke"] += 1
            elif b.my_win is True:
                st["defended"] += 1
            if b.versus_time > st["last_ts"]:
                st["last_ts"] = b.versus_time
                if b.opp_name:
                    st["name"] = b.opp_name

        top_opponents = sorted(
            opp_stats.values(),
            key=lambda x: (-x["total"], -x["broke"], -x["last_ts"]),
        )[:5]

        # 高频来犯进攻队 Top 8
        opp_atk_stats: Dict[Tuple[int, ...], Dict[str, Any]] = {}
        my_def_stats: Dict[Tuple[int, ...], Dict[str, Any]] = {}

        for b in def_battles:
            for idx_t, t in enumerate(b.opp_teams):
                if len(t) != 5:
                    continue
                norm = [norm_unit_id(u) for u in t]
                k = tuple(sorted(norm))
                st = opp_atk_stats.setdefault(
                    k, {"team": norm, "total": 0, "broke": 0}
                )
                st["total"] += 1
                broke = b.my_win is False
                if arena_type == "pjjc" and b.round_results and idx_t < len(b.round_results):
                    broke = int(b.round_results[idx_t]) == 2
                if broke:
                    st["broke"] += 1

            for idx_t, t in enumerate(b.my_teams):
                if len(t) != 5:
                    continue
                norm = [norm_unit_id(u) for u in t]
                k = tuple(sorted(norm))
                st = my_def_stats.setdefault(
                    k, {"team": norm, "total": 0, "defended": 0, "broke": 0}
                )
                st["total"] += 1
                if arena_type == "pjjc" and b.round_results and idx_t < len(b.round_results):
                    rr = int(b.round_results[idx_t])
                    if rr == 1:
                        st["defended"] += 1
                    elif rr == 2:
                        st["broke"] += 1
                else:
                    if b.my_win is True:
                        st["defended"] += 1
                    elif b.my_win is False:
                        st["broke"] += 1

        top_opp_attacks = sorted(
            opp_atk_stats.values(),
            key=lambda x: (-x["total"], -x["broke"]),
        )[:8]

        weakest_my_defs = sorted(
            [v for v in my_def_stats.values() if v["broke"] > 0],
            key=lambda x: (-x["broke"], x["defended"] / max(1, x["total"])),
        )[:5]

        strongest_my_defs = sorted(
            [v for v in my_def_stats.values() if v["defended"] > 0],
            key=lambda x: (-(x["defended"] / max(1, x["total"])), -x["defended"]),
        )[:3]

        return {
            "days": int(days),
            "total_battles": len(battles),
            "def_total": len(def_battles),
            "def_wins": def_wins,
            "def_losses": def_losses,
            "def_win_rate": (def_wins / (def_wins + def_losses)) if (def_wins + def_losses) > 0 else None,
            "atk_total": len(atk_battles),
            "atk_wins": atk_wins,
            "atk_losses": atk_losses,
            "atk_win_rate": (atk_wins / (atk_wins + atk_losses)) if (atk_wins + atk_losses) > 0 else None,
            "top_opponents": top_opponents,
            "top_opp_attacks": top_opp_attacks,
            "weakest_my_defs": weakest_my_defs,
            "strongest_my_defs": strongest_my_defs,
            "recent_def_battles": def_battles[:5],
        }


intel_store = ArenaIntelStore()
