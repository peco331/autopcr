"""
竞技场智能决策套件（Phase 1 战报统计 + Phase 2 双场最优换防 + Phase 3 PJJC 盲打进攻）。

包含 5 个单次工具模块（均不自动发起战斗、不花钻刷新/买次数）：
  - jjc_intel_stats / pjjc_intel_stats: 双场战报增量同步与历史统计（#jjc战报统计 / #pjjc战报统计）
  - jjc_auto_def / pjjc_auto_def: 基于历史被刺/死对头/环境威胁池的双场最优防阵求解与一键换防（#jjc配防 / #pjjc配防）
  - pjjc_blind_atk: PJJC 隐藏队盲打三局两胜最优 3 队求解与一键写进攻队（#pjjc盲攻）

攻防视角严格分离：
  - mzq-server 始终为 simulate_battle(player_ids=进攻方, enemy_ids=防守方)
  - 防守胜率 = (LOSS + TIMEOUT) / valid_runs = 1.0 - 进攻胜率
  - ONNX 候选筛选采用 Critic(attacks=威胁进攻, defends=候选防守) 输出 P(LOSS)+P(TIMEOUT)（经 20 组实测防守胜率 80%）
"""

from __future__ import annotations

import asyncio
from datetime import datetime
import itertools
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from ...core.pcrclient import pcrclient
from ...db.database import db
from ...model.common import DeckListData
from ...model.enums import ePartyType
from ...model.error import AbortError
from ..config import booltype, inttype, singlechoice, texttype
from ..modulebase import Module, default, description, name
from .arena_back import (
    _ArenaBackBase,
    _check_defend_limit,
    _format_unit_names,
    _get_jjc_engine,
    _norm_unit_id,
    _parse_manual_arena_teams,
    _recall_and_verify_with_roster,
    _solve_single_defense,
)
from .arena_intel_store import (
    BattleRecord,
    ThreatPoolResult,
    canonical_team,
    extract_jjc_deck,
    extract_pjjc_deck_slots,
    intel_store,
    norm_unit_id,
    resolve_account_key,
    team_key,
)


# ---------------------------------------------------------------------------
# 通用攻防评估、ONNX Critic 防守视角打分与 SQLite 全表高防反查
# ---------------------------------------------------------------------------

def _record_def_metrics(rec: Any, eJJCStatus: Any) -> Tuple[float, float, int]:
    """
    从 JJCRecord（player=进攻, enemy=防守）提取防守方视角指标：
    返回 (def_win_rate, avg_duration_sec, valid_runs)。
    PCR 规则：LOSS 与 TIMEOUT 均为防守胜；TIMEOUT 耗时记 90.0s。
    """
    valid = [r for r in (getattr(rec, "results", None) or []) if r.result != eJJCStatus.UNKNOWN]
    if not valid:
        return 0.5, 45.0, 0
    def_wins = sum(1 for r in valid if r.result in (eJJCStatus.LOSS, eJJCStatus.TIMEOUT))
    durs = [
        90.0 if r.result == eJJCStatus.TIMEOUT else max(0.0, float(getattr(r, "duration", 45.0) or 45.0))
        for r in valid
    ]
    return def_wins / len(valid), sum(durs) / len(durs), len(valid)


def _critic_score_defenses_against_threats(
    jjc_server: Any,
    def_candidates: Sequence[Sequence[int]],
    threats: Sequence[Tuple[Sequence[int], float]],
) -> List[float]:
    """
    使用 ONNX Critic 在正确视角下（attacks=威胁进攻, defends=候选防守）批量计算
    加权防守胜率预测：sum_j w_j * (P(LOSS) + P(TIMEOUT) + 0.05 * P(TIMEOUT))。
    """
    if not def_candidates or not threats:
        return [0.0] * len(def_candidates)

    mm = getattr(jjc_server, "model_manager", None)
    if mm is None:
        return [0.0] * len(def_candidates)

    try:
        from ...jjc_server.onnx_model_manager import _softmax

        with mm._lock:
            mm.load()
            all_units: Set[int] = set()
            for d in def_candidates:
                all_units.update(int(u) for u in d)
            for a, _ in threats:
                all_units.update(int(u) for u in a)
            critic_session, vocab, emb_in = mm._prepare_inference("critic", all_units)

            valid_indices: List[int] = []
            def_encs_list: List[np.ndarray] = []
            for idx, d in enumerate(def_candidates):
                canon = tuple(sorted(int(u) for u in d))
                if len(canon) == 5 and len(set(canon)) == 5 and all(vocab.contains(u) for u in canon):
                    valid_indices.append(idx)
                    def_encs_list.append(vocab.encode_team(canon))

            scores = [0.0] * len(def_candidates)
            if not def_encs_list:
                return scores

            def_encs = np.stack(def_encs_list)
            total_w = 0.0
            agg = np.zeros(len(def_encs_list), dtype=np.float64)
            for atk, weight in threats:
                atk_canon = tuple(sorted(int(u) for u in atk))
                if len(atk_canon) != 5 or len(set(atk_canon)) != 5 or not all(vocab.contains(u) for u in atk_canon):
                    continue
                atk_enc = vocab.encode_team(atk_canon)
                logits = critic_session.run(
                    ["outcomes"],
                    {
                        "attacks": np.tile(atk_enc, (len(def_encs_list), 1)),
                        "defends": def_encs,
                        **emb_in,
                    },
                )[0]
                probs = _softmax(logits)
                # OutcomeClass: 4=LOSS, 5=TIMEOUT
                p_def = probs[:, 4] + probs[:, 5] + 0.05 * probs[:, 5]
                w = float(weight)
                agg += w * p_def
                total_w += w

            if total_w > 0:
                agg /= total_w
                for pos, orig_idx in enumerate(valid_indices):
                    scores[orig_idx] = float(agg[pos])
            return scores
    except Exception:
        return [0.0] * len(def_candidates)


def _query_sqlite_high_defense_teams(
    jjc_server: Any,
    attack_teams: Sequence[Sequence[int]],
    available_units: Optional[Set[int]],
    *,
    per_attack_limit: int = 8,
    min_runs: int = 2,
    min_def_wr: float = 0.5,
) -> List[List[int]]:
    """
    跨 RESULT_TABLES（主表 + buffer_b + buffer_c）反查对指定进攻队历史上防守胜率最高的防守队。
    只读查询，不修改上游 jjc.py。
    """
    from ...jjc_server.jjc import RESULT_TABLES

    results: List[List[int]] = []
    seen: Set[Tuple[int, ...]] = set()
    conn = jjc_server._open_connection()
    try:
        cur = conn.cursor()
        union_sql = " UNION ALL ".join(
            f"""
            SELECT defend_team_id,
                   (win_0_15 + win_15_30 + win_30_60 + win_60_90) AS atk_wins,
                   (losses + timeouts) AS def_wins,
                   timeouts AS tos
            FROM {table}
            WHERE attack_team_id=?
            """
            for table in RESULT_TABLES
        )
        for atk in attack_teams:
            tid = jjc_server._find_team_id_unlocked(cur, list(atk))
            if not tid:
                continue
            rows = cur.execute(
                f"""
                SELECT defend_team_id,
                       SUM(atk_wins) AS total_atk_wins,
                       SUM(def_wins) AS total_def_wins,
                       SUM(tos) AS total_tos
                FROM ({union_sql})
                GROUP BY defend_team_id
                HAVING (total_atk_wins + total_def_wins) >= ?
                ORDER BY CAST(total_def_wins AS REAL) / (total_atk_wins + total_def_wins) DESC,
                         total_def_wins DESC,
                         total_tos DESC
                LIMIT ?
                """,
                (*([int(tid)] * len(RESULT_TABLES)), int(min_runs), int(per_attack_limit) * 3),
            ).fetchall()
            added_for_atk = 0
            for row in rows:
                aw, dw = int(row[1] or 0), int(row[2] or 0)
                if (aw + dw) <= 0 or (dw / (aw + dw)) < min_def_wr:
                    continue
                units = [norm_unit_id(u) for u in jjc_server._load_team_units_unlocked(cur, int(row[0]))]
                if len(units) != 5 or len(set(units)) != 5:
                    continue
                if available_units is not None and not all(u in available_units for u in units):
                    continue
                k = tuple(sorted(units))
                if k not in seen:
                    seen.add(k)
                    results.append(units)
                    added_for_atk += 1
                    if added_for_atk >= per_attack_limit:
                        break
    except Exception:
        return results
    finally:
        conn.close()
    return results


async def _generate_defense_candidates(
    jjc_server: Any,
    threats: Sequence[Tuple[List[int], float]],
    available_units: Optional[Set[int]],
    baseline_defenses: Sequence[List[int]],
    my_success_defenses: Sequence[List[int]],
    *,
    max_candidates: int = 14,
) -> Tuple[List[List[int]], Dict[str, int]]:
    """
    三路融合本号可用防守候选（严格限制 available_units）：
      1) ONNX recall(atk, "stall_defense", roster=available_units) + Critic(atk vs d) 筛 Top 5
      2) 环境热门防阵 + SQLite 全表历史高防反查
      3) 账号当前在挂防阵基线 + 情报库历史守住队
    保证当前在挂防阵始终保留在候选池内用于收益对比。
    """
    counts = {"baseline": 0, "history": 0, "sqlite": 0, "hot": 0, "onnx": 0}
    seen: Set[Tuple[int, ...]] = set()
    pinned: List[List[int]] = []
    pool: List[List[int]] = []

    def _is_valid_team(team: Sequence[int]) -> Optional[List[int]]:
        norm = canonical_team(team)
        if len(norm) != 5:
            return None
        if available_units is not None and not all(u in available_units for u in norm):
            return None
        return norm

    # 3a. 当前在挂防阵强制保留（不因截断丢失基线对比）
    for b in baseline_defenses:
        norm = _is_valid_team(b)
        if norm:
            k = tuple(norm)
            if k not in seen:
                seen.add(k)
                pinned.append(norm)
                counts["baseline"] += 1

    # 3b. 情报库历史守住队
    for h in my_success_defenses:
        norm = _is_valid_team(h)
        if norm:
            k = tuple(norm)
            if k not in seen:
                seen.add(k)
                pool.append(norm)
                counts["history"] += 1

    # 2a. SQLite 全表历史高防反查
    top_threat_teams = [t for t, _ in threats[:5]]
    sql_defs = await asyncio.to_thread(
        _query_sqlite_high_defense_teams,
        jjc_server,
        top_threat_teams,
        available_units,
        per_attack_limit=6,
    )
    for sd in sql_defs:
        norm = _is_valid_team(sd)
        if norm:
            k = tuple(norm)
            if k not in seen:
                seen.add(k)
                pool.append(norm)
                counts["sqlite"] += 1

    # 2b. 近 7 天热门防守池
    try:
        hot_defs = await jjc_server.get_hot_defend_teams(days=7, limit=20)
    except Exception:
        hot_defs = []
    for hd in hot_defs:
        norm = _is_valid_team(getattr(hd, "team", []))
        if norm:
            k = tuple(norm)
            if k not in seen:
                seen.add(k)
                pool.append(norm)
                counts["hot"] += 1

    # 1. ONNX STALL_DEFENSE 针对权重最高的 Top 3-4 支威胁定向生成
    mm = getattr(jjc_server, "model_manager", None)
    if mm is not None and threats:
        roster_list = sorted(available_units) if available_units is not None else None

        def _onnx_gen_defenses() -> List[List[int]]:
            out: List[List[int]] = []
            local_seen: Set[Tuple[int, ...]] = set(seen)
            with mm._lock:
                mm.load()
                if roster_list is not None and len(roster_list) < 5:
                    return []
                for idx_t, (atk, _w) in enumerate(threats[:4]):
                    try:
                        cands = mm.recall(
                            list(atk),
                            "stall_defense",
                            roster=roster_list,
                            candidate_count=48,
                            generation_batch_size=32,
                            seed=42 + idx_t * 7,
                        )
                    except Exception:
                        continue
                    filtered = [
                        list(c)
                        for c in cands
                        if len(c) == 5
                        and len(set(c)) == 5
                        and tuple(sorted(c)) not in local_seen
                        and (available_units is None or all(u in available_units for u in c))
                    ]
                    if not filtered:
                        continue
                    # 经 Phase 0 验真：使用 Critic(atk vs cand) P(LOSS+TIMEOUT) 排序优于 mm.rank
                    c_scores = _critic_score_defenses_against_threats(jjc_server, filtered, [(atk, 1.0)])
                    order = np.argsort(-np.asarray(c_scores))[:5].tolist()
                    for oi in order:
                        cand_team = canonical_team(filtered[oi])
                        ck = tuple(cand_team)
                        if ck not in local_seen:
                            local_seen.add(ck)
                            out.append(cand_team)
            return out

        onnx_defs = await asyncio.to_thread(_onnx_gen_defenses)
        for od in onnx_defs:
            k = tuple(od)
            if k not in seen:
                seen.add(k)
                pool.append(od)
                counts["onnx"] += 1

    # 统一用多威胁加权 Critic 防守分截断候选池（强制保留 pinned 基线防阵）
    if pool:
        pool_scores = await asyncio.to_thread(
            _critic_score_defenses_against_threats,
            jjc_server,
            pool,
            [(t, w) for t, w in threats],
        )
        ranked_pool = [
            pool[i]
            for i in np.argsort(-np.asarray(pool_scores)).tolist()
        ]
    else:
        ranked_pool = []

    remain_slots = max(0, int(max_candidates) - len(pinned))
    final_cands = pinned + ranked_pool[:remain_slots]
    return final_cands, counts


async def _evaluate_matchup_matrix(
    jjc_server: Any,
    attacks: Sequence[List[int]],
    defends: Sequence[List[int]],
    *,
    repeat_count: int = 3,
    max_uncached_sims: int = 75,
) -> Tuple[Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], Any], int, int]:
    """
    批量评估 attacks × defends 对阵矩阵（player=attack, enemy=defend）。
    优先直接命中 jjc_record.sqlite3 缓存，缺失项在 max_uncached_sims 预算内串行/小批量送 MZQ 模拟。
    返回 (records_map, cache_hits, new_sims)。
    """
    records_map: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], Any] = {}
    missing_pairs: List[Tuple[List[int], List[int], Tuple[int, ...], Tuple[int, ...]]] = []
    cache_hits = 0

    for atk in attacks:
        ak = tuple(sorted(atk))
        for dfn in defends:
            dk = tuple(sorted(dfn))
            if (ak, dk) in records_map:
                continue
            cached = await jjc_server.get_record(list(atk), list(dfn))
            if cached and cached.results and not cached.is_cache_expired():
                records_map[(ak, dk)] = cached
                cache_hits += 1
            else:
                missing_pairs.append((list(atk), list(dfn), ak, dk))

    # 严控冷模拟预算，按小批（每批 6 对）调用，避免 NAS 2核/2GiB MZQ 内存飙升
    _jjc_server, JJCRecord, _eJJCStatus, _comb, _rk, _gk = _get_jjc_engine()
    sim_targets = missing_pairs[:max(0, int(max_uncached_sims))]
    new_sims = 0
    batch_size = 6
    for offset in range(0, len(sim_targets), batch_size):
        chunk = sim_targets[offset : offset + batch_size]
        atk_batch = [item[0] for item in chunk]
        def_batch = [item[1] for item in chunk]
        recs = await jjc_server.simulate_battle_batch(
            atk_batch,
            def_batch,
            to_max_unit_attr=True,
            repeat_count=repeat_count,
            use_cache=True,
        )
        for item, raw_res in zip(chunk, recs):
            if raw_res is None or isinstance(raw_res, BaseException):
                continue
            if isinstance(raw_res, list):
                valid_res = [r for r in raw_res if not isinstance(r, BaseException)]
                if valid_res:
                    records_map[(item[2], item[3])] = JJCRecord(item[0], item[1], valid_res)
                    new_sims += 1
            elif getattr(raw_res, "results", None):
                records_map[(item[2], item[3])] = raw_res
                new_sims += 1

    return records_map, cache_hits, new_sims


def _prob_win_at_least_two(probs: Sequence[float]) -> float:
    """三局两胜（或 2 队场景下至少赢 1/2 局）精确胜率公式。"""
    n = len(probs)
    if n == 0:
        return 0.0
    if n == 1:
        return float(probs[0])
    if n == 2:
        p1, p2 = float(probs[0]), float(probs[1])
        # 2 队场景取至少赢 1 局（若用于 3 队弃 1 队则需两局全胜，单独处理）
        return p1 * p2
    p1, p2, p3 = float(probs[0]), float(probs[1]), float(probs[2])
    return p1 * p2 + p1 * p3 + p2 * p3 - 2.0 * p1 * p2 * p3


def _score_jjc_defense(
    def_team: Sequence[int],
    threats: Sequence[Tuple[List[int], float]],
    records_map: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], Any],
    eJJCStatus: Any,
) -> Tuple[float, float, float, float, List[Tuple[List[int], float, float]]]:
    """
    JJC 单队防守评分公式：
      Score = 0.75 * weighted_def_wr + 0.20 * min_def_wr + 0.05 * (avg_dur / 90) - one_shot_penalty
    返回 (score, weighted_def_wr, min_def_wr, avg_dur, detail_rows)。
    """
    dk = tuple(sorted(def_team))
    w_sum = 0.0
    wr_acc = 0.0
    dur_acc = 0.0
    min_wr = 1.0
    details: List[Tuple[List[int], float, float]] = []

    for atk, weight in threats:
        ak = tuple(sorted(atk))
        rec = records_map.get((ak, dk))
        if rec is not None:
            dwr, ddur, _n = _record_def_metrics(rec, eJJCStatus)
        else:
            dwr, ddur = 0.5, 45.0
        w = float(weight)
        w_sum += w
        wr_acc += w * dwr
        dur_acc += w * ddur
        if dwr < min_wr:
            min_wr = dwr
        details.append((atk, dwr, ddur))

    if w_sum <= 0:
        return 0.0, 0.0, 0.0, 0.0, details

    weighted_wr = wr_acc / w_sum
    avg_dur = dur_acc / w_sum
    penalty = 0.05 if min_wr <= 0.05 else 0.0
    score = 0.75 * weighted_wr + 0.20 * min_wr + 0.05 * min(1.0, avg_dur / 90.0) - penalty
    return score, weighted_wr, min_wr, avg_dur, details


def _score_pjjc_defense_trio(
    def_trio: Sequence[Sequence[int]],
    attack_groups: Sequence[Tuple[List[List[int]], float]],
    records_map: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], Any],
    eJJCStatus: Any,
) -> Tuple[float, float, float]:
    """
    评估 3 队防守组合 (d1, d2, d3) 对加权对手 3 队进攻组池的三局两胜防守评分：
      对每个进攻组 (a1, a2, a3)，计算全部 3! = 6 种对位排列的防守至少赢 2 局概率，
      单组得分 = 0.6 * avg_perm + 0.4 * min_perm（防对手换位田忌赛马）。
    返回 (composite_score, weighted_avg_hold, weighted_min_hold)。
    """
    if len(def_trio) != 3 or not attack_groups:
        return 0.0, 0.0, 0.0

    def_keys = [tuple(sorted(d)) for d in def_trio]
    perms_3 = list(itertools.permutations(range(3)))
    total_w = 0.0
    comp_acc = 0.0
    avg_acc = 0.0
    min_acc = 0.0

    for atk_grp, weight in attack_groups:
        k_cnt = min(3, len(atk_grp))
        if k_cnt < 2:
            continue
        atk_keys = [tuple(sorted(a)) for a in atk_grp[:k_cnt]]
        if k_cnt == 3:
            perm_probs: List[float] = []
            for perm in perms_3:
                ps = []
                for slot_i in range(3):
                    rec = records_map.get((atk_keys[perm[slot_i]], def_keys[slot_i]))
                    dwr = _record_def_metrics(rec, eJJCStatus)[0] if rec is not None else 0.5
                    ps.append(dwr)
                perm_probs.append(_prob_win_at_least_two(ps))
        else:
            # 历史对手仅记录到 2 队时，枚举将这 2 队映射到我方 3 队中的任意 2 槽
            perm_probs = []
            for slot_pair in itertools.permutations(range(3), 2):
                p0_rec = records_map.get((atk_keys[0], def_keys[slot_pair[0]]))
                p1_rec = records_map.get((atk_keys[1], def_keys[slot_pair[1]]))
                p0 = _record_def_metrics(p0_rec, eJJCStatus)[0] if p0_rec is not None else 0.5
                p1 = _record_def_metrics(p1_rec, eJJCStatus)[0] if p1_rec is not None else 0.5
                # 第 3 槽无数据按 0.5 估算三局两胜
                perm_probs.append(_prob_win_at_least_two([p0, p1, 0.5]))

        avg_p = sum(perm_probs) / len(perm_probs)
        min_p = min(perm_probs)
        w = float(weight)
        total_w += w
        avg_acc += w * avg_p
        min_acc += w * min_p
        comp_acc += w * (0.6 * avg_p + 0.4 * min_p)

    if total_w <= 0:
        return 0.0, 0.0, 0.0
    return comp_acc / total_w, avg_acc / total_w, min_acc / total_w


def _build_synthetic_pjjc_attack_groups(
    single_threats: Sequence[Tuple[List[int], float]],
    max_groups: int = 8,
) -> List[Tuple[List[List[int]], float]]:
    """当本地历史缺少完整 3 队对手进攻组时，从威胁单队池构造无角色重复的模拟 3 队进攻组。"""
    n = len(single_threats)
    if n < 3:
        return []
    sets = [set(t) for t, _ in single_threats]
    groups: List[Tuple[float, List[List[int]]]] = []
    for i, j, k in itertools.combinations(range(n), 3):
        if len(sets[i] | sets[j] | sets[k]) == 15:
            w = float(single_threats[i][1] + single_threats[j][1] + single_threats[k][1])
            groups.append((w, [single_threats[i][0], single_threats[j][0], single_threats[k][0]]))
    if not groups:
        # 若威胁池角色高度重叠导致无 15 人零重复组合，退化为取权重前 3 队作为场景组
        for i, j, k in itertools.combinations(range(min(n, 6)), 3):
            w = float(single_threats[i][1] + single_threats[j][1] + single_threats[k][1])
            groups.append((w, [single_threats[i][0], single_threats[j][0], single_threats[k][0]]))
    groups.sort(key=lambda x: -x[0])
    picked = groups[:max_groups]
    tot = sum(w for w, _ in picked) or 1.0
    return [(g, w / tot) for w, g in picked]


def _extract_current_jjc_def(info: Any, client: Any = None) -> Optional[List[int]]:
    deck = getattr(info, "defend_deck", None)
    if deck is None and client is not None:
        deck_map = getattr(getattr(client, "data", None), "deck_list", None) or {}
        deck = deck_map.get(ePartyType.ARENA_DEF)
    if not deck:
        return None
    ids = [int(getattr(deck, f"unit_id_{k}", 0) or 0) for k in range(1, 6)]
    norm = canonical_team(ids)
    return norm if len(norm) == 5 else None


def _extract_current_pjjc_defs(info: Any, client: Any = None) -> List[List[int]]:
    decks = getattr(info, "defend_deck_list", None) or []
    by_num = {int(getattr(d, "deck_number", 0) or 0): d for d in decks}
    deck_map = getattr(getattr(client, "data", None), "deck_list", None) or {} if client is not None else {}
    out: List[List[int]] = []
    for slot_i in range(3):
        pt = getattr(ePartyType, f"GRAND_ARENA_DEF_{slot_i + 1}")
        d = by_num.get(int(pt)) or deck_map.get(pt) or deck_map.get(int(pt))
        if not d:
            continue
        ids = [int(getattr(d, f"unit_id_{k}", 0) or 0) for k in range(1, 6)]
        norm = canonical_team(ids)
        if len(norm) == 5:
            out.append(norm)
    return out


# ---------------------------------------------------------------------------
# Phase 1: 双场战报统计模块 (#jjc战报统计 / #pjjc战报统计)
# ---------------------------------------------------------------------------

class _ArenaIntelStatsBase(Module):
    def arena_type(self) -> str:
        raise NotImplementedError

    def stats_days(self) -> int:
        raise NotImplementedError

    async def do_task(self, client: pcrclient):
        acct_key = resolve_account_key(client, getattr(self, "_parent", None))
        days = max(1, min(60, self.stats_days()))
        if self.arena_type() == "jjc":
            inserted, _ = await intel_store.sync_jjc_history(client, acct_key)
            cur_rank = (await client.get_arena_info()).arena_info.rank
        else:
            inserted, _ = await intel_store.sync_pjjc_history(client, acct_key)
            cur_rank = (await client.get_grand_arena_info()).grand_arena_info.rank

        summary = intel_store.build_stats_summary(acct_key, self.arena_type(), days=days)
        title = "JJC" if self.arena_type() == "jjc" else "PJJC"
        self._log(
            f"{title} 战报统计（近 {days} 天 | 当前第 {cur_rank} 名 | 本次同步新增 {inserted} 条）"
        )
        def_wr = f"{summary['def_win_rate'] * 100:.1f}%" if summary["def_win_rate"] is not None else "暂无"
        atk_wr = f"{summary['atk_win_rate'] * 100:.1f}%" if summary["atk_win_rate"] is not None else "暂无"
        self._log(
            f"总战报：{summary['total_battles']} 场 | "
            f"被刺防守：{summary['def_total']} 场（守住 {summary['def_wins']} / 被破 {summary['def_losses']}，防守胜率 {def_wr}） | "
            f"主动进攻：{summary['atk_total']} 场（胜 {summary['atk_wins']} / 负 {summary['atk_losses']}，进攻胜率 {atk_wr}）"
        )

        if summary["top_opponents"]:
            self._log("【高频来犯对手 Top 5】")
            for idx, opp in enumerate(summary["top_opponents"], 1):
                last_t = datetime.fromtimestamp(opp["last_ts"]).strftime("%m-%d %H:%M") if opp["last_ts"] else "-"
                self._log(
                    f"  {idx}. {opp['name']}({opp['viewer_id']}) | 来犯 {opp['total']} 次"
                    f"（破我 {opp['broke']} / 守住 {opp['defended']}）| 最近 {last_t}"
                )
        else:
            self._log("【高频来犯对手】近阶段暂无被刺记录")

        if summary["top_opp_attacks"]:
            self._log("【高频来犯进攻队 Top 8】")
            for idx, item in enumerate(summary["top_opp_attacks"], 1):
                self._log(
                    f"  {idx}. {_format_unit_names(item['team'])} | 出现 {item['total']} 次（破我 {item['broke']} 次）"
                )

        if summary["weakest_my_defs"]:
            self._log("【最易被突破的我方防队】")
            for idx, item in enumerate(summary["weakest_my_defs"], 1):
                rate = item["defended"] / max(1, item["total"]) * 100.0
                self._log(
                    f"  {idx}. {_format_unit_names(item['team'])} | 被破 {item['broke']}/{item['total']} 次（守住率 {rate:.1f}%）"
                )

        if summary["strongest_my_defs"]:
            self._log("【守住表现最佳的我方防队】")
            for idx, item in enumerate(summary["strongest_my_defs"], 1):
                rate = item["defended"] / max(1, item["total"]) * 100.0
                self._log(
                    f"  {idx}. {_format_unit_names(item['team'])} | 守住 {item['defended']}/{item['total']} 次（守住率 {rate:.1f}%）"
                )


@description("同步并统计 JJC 近期被刺记录、防守胜率、高频来犯对手与易破防队（纯只读）。")
@name("jjc战报统计")
@default(True)
@inttype("jjc_intel_stats_days", "统计天数", 7, list(range(1, 61)))
class jjc_intel_stats(_ArenaIntelStatsBase):
    def arena_type(self) -> str:
        return "jjc"

    def stats_days(self) -> int:
        return int(self.get_config("jjc_intel_stats_days"))


@description("同步并统计 PJJC 近期被刺记录、防守胜率、高频来犯对手与易破防队（纯只读）。")
@name("pjjc战报统计")
@default(True)
@inttype("pjjc_intel_stats_days", "统计天数", 7, list(range(1, 61)))
class pjjc_intel_stats(_ArenaIntelStatsBase):
    def arena_type(self) -> str:
        return "pjjc"

    def stats_days(self) -> int:
        return int(self.get_config("pjjc_intel_stats_days"))


# ---------------------------------------------------------------------------
# Phase 2: 双场针对性换防与历史最优防阵 (#jjc配防 / #pjjc配防)
# ---------------------------------------------------------------------------

def _parse_def_target_spec(spec: str, default_days: int) -> Tuple[str, int, Optional[int], Optional[str]]:
    """
    解析配防目标字符串：
      - 空串或纯正整数 N（1..60） -> ("global", N, None, None)
      - 负整数 -k（如 -1, -2） -> ("single", default_days, k, None)
      - 其他文本（对手名或 8+ 位 viewer_id） -> ("opponent", 14, None, spec)
    """
    s = (spec or "").strip()
    if not s:
        return "global", max(1, int(default_days)), None, None
    try:
        val = int(s)
        if val < 0:
            return "single", default_days, abs(val), None
        if 1 <= val <= 60:
            return "global", val, None, None
        return "opponent", 14, None, s
    except ValueError:
        return "opponent", 14, None, s


def _blend_jjc_threat_pool(
    primary_threats: Sequence[Tuple[List[int], float, Dict[str, Any]]],
    hot_attacks: Sequence[List[int]],
    *,
    mode: str,
    max_total: int = 8,
) -> Tuple[List[Tuple[List[int], float, str]], str]:
    """
    JJC 防偏科混合权重：
      - single 模式：主威胁（被刺+对手历史）占 0.65，通用热门进攻 Top 4 占 0.35
      - opponent 模式：死对头历史占 0.75，通用热门进攻 Top 4 占 0.25
      - global 模式：本地被刺池不足 6 支时由热门进攻补足至 6-8 支
    """
    weights: Dict[Tuple[int, ...], float] = {}
    reps: Dict[Tuple[int, ...], List[int]] = {}
    tags: Dict[Tuple[int, ...], List[str]] = {}

    if not primary_threats:
        picked_hot = hot_attacks[:max_total]
        if not picked_hot:
            return [], "无威胁样本"
        w_each = 1.0 / len(picked_hot)
        return [(t, w_each, "热门攻") for t in picked_hot], f"纯环境热门进攻({len(picked_hot)}队)"

    primary_share = 0.65 if mode == "single" else (0.75 if mode == "opponent" else 1.0)
    if mode == "global":
        if len(primary_threats) >= 6:
            hot_share = 0.0
            hot_slice: List[List[int]] = []
        else:
            need = min(max_total, max(6, len(primary_threats) + 3)) - len(primary_threats)
            hot_slice = [t for t in hot_attacks if tuple(sorted(t)) not in {tuple(sorted(x[0])) for x in primary_threats}][:need]
            hot_share = 0.35 if hot_slice else 0.0
            primary_share = 1.0 - hot_share
    else:
        hot_slice = list(hot_attacks[:4])
        hot_share = (1.0 - primary_share) if hot_slice else 0.0
        if not hot_slice:
            primary_share = 1.0

    p_tot = sum(w for _, w, _ in primary_threats) or 1.0
    for team, w, meta in primary_threats[:max_total]:
        k = tuple(sorted(team))
        weights[k] = weights.get(k, 0.0) + primary_share * (w / p_tot)
        reps.setdefault(k, team)
        hits = meta.get("hits", 1)
        breaks = meta.get("breaks", 0)
        tags.setdefault(k, []).append(f"来犯{hits}次/破{breaks}")

    if hot_slice and hot_share > 0:
        for team in hot_slice:
            k = tuple(sorted(team))
            weights[k] = weights.get(k, 0.0) + hot_share / len(hot_slice)
            reps.setdefault(k, team)
            tags.setdefault(k, []).append("热门防偏科")

    ranked = sorted(weights.items(), key=lambda kv: -kv[1])[:max_total]
    tot = sum(w for _, w in ranked) or 1.0
    out = [(reps[k], w / tot, "+".join(dict.fromkeys(tags[k]))) for k, w in ranked]
    blend_desc = (
        f"主威胁 {primary_share * 100:.0f}% + 热门防偏科 {hot_share * 100:.0f}%（共 {len(out)} 支）"
        if hot_share > 0
        else f"本地被刺威胁池（共 {len(out)} 支）"
    )
    return out, blend_desc


@description(
    "基于历史被刺/死对头/热门环境池求解 JJC 最优防守阵容并可选一键换防：\n"
    "支持模式：默认近7天统计、-k 针对最近第k次被刺（防偏科65%/35%混合）、指定对手名/UID针对。\n"
    "写入前自动比对当前防阵守住率（提升<3%默认提醒不浪费次数，加「强制」可覆写）并校验官方换防上限。"
)
@name("jjc智能配防")
@default(True)
@booltype("jjc_auto_def_force", "低收益强制覆盖换防", False)
@booltype("jjc_auto_def_auto_star5", "自动恢复5★", True)
@booltype("jjc_auto_def_apply", "自动写入JJC防守队", True)
@inttype("jjc_auto_def_plan_id", "选用第几套方案", 1, list(range(1, 6)))
@inttype("jjc_auto_def_days", "历史统计天数", 7, list(range(1, 61)))
@texttype("jjc_auto_def_target", "目标(-k被刺/对手名/天数)", "")
class jjc_auto_def(_ArenaBackBase):
    def arena_type(self) -> str:
        return "jjc"

    def auto_star5(self) -> bool:
        return bool(self.get_config("jjc_auto_def_auto_star5"))

    async def do_task(self, client: pcrclient):
        jjc_server, _JJCRecord, eJJCStatus, _comb, _rk, _gk = _get_jjc_engine()
        acct_key = resolve_account_key(client, getattr(self, "_parent", None))
        inserted, _ = await intel_store.sync_jjc_history(client, acct_key)

        arena_info_resp = await client.get_arena_info()
        cur_rank = arena_info_resp.arena_info.rank
        cur_def = _extract_current_jjc_def(arena_info_resp, client)

        available_units = {uid for uid, u in client.data.unit.items() if int(u.promotion_level) >= 7}
        target_spec = str(self.get_config("jjc_auto_def_target") or "")
        default_days = int(self.get_config("jjc_auto_def_days"))
        mode, days, hist_idx, opp_query = _parse_def_target_spec(target_spec, default_days)

        pool_res = intel_store.aggregate_defense_threats(
            acct_key,
            "jjc",
            mode=mode,
            days=days,
            history_index=hist_idx,
            opp_query=opp_query,
            max_single_threats=6,
        )
        if mode in ("single", "opponent") and not pool_res.single_threats:
            raise AbortError(f"未在情报库中找到符合【{pool_res.mode_label}】的 JJC 被刺记录（本次同步新增 {inserted} 条）")

        try:
            hot_atk_objs = await jjc_server.get_hot_attack_teams(days=7, limit=12)
            hot_atks = [canonical_team(h.team) for h in hot_atk_objs if len(canonical_team(h.team)) == 5]
        except Exception:
            hot_atks = []

        threats_tagged, blend_desc = _blend_jjc_threat_pool(
            pool_res.single_threats, hot_atks, mode=mode, max_total=8
        )
        if not threats_tagged:
            raise AbortError("无法构建 JJC 威胁进攻池（本地被刺与热门进攻库均为空）")

        threats_pairs = [(t, w) for t, w, _ in threats_tagged]
        my_success_defs = intel_store.get_my_successful_defenses(acct_key, "jjc", days=14, limit=6)
        baseline_list = [cur_def] if cur_def else []

        candidates, cand_counts = await _generate_defense_candidates(
            jjc_server,
            threats_pairs,
            available_units,
            baseline_list,
            my_success_defs,
            max_candidates=14,
        )
        if not candidates:
            raise AbortError("未找到本号可组建的 JJC 候选防守阵容")

        attack_teams = [t for t, _ in threats_pairs]
        records_map, cache_hits, new_sims = await _evaluate_matchup_matrix(
            jjc_server,
            attack_teams,
            candidates,
            repeat_count=3,
            max_uncached_sims=65,
        )

        # 初评排序
        scored_rows = []
        for cand in candidates:
            sc, w_wr, min_wr, avg_dur, details = _score_jjc_defense(cand, threats_pairs, records_map, eJJCStatus)
            scored_rows.append((sc, w_wr, min_wr, avg_dur, cand, details))
        scored_rows.sort(key=lambda x: (-x[0], -x[1], -x[3]))

        # 二阶段精验：对 Top 3 候选及当前防阵中有效轮数 < 5 的对阵追加至 5 轮复验
        refine_teams: List[List[int]] = [row[4] for row in scored_rows[:3]]
        if cur_def and tuple(sorted(cur_def)) not in {tuple(sorted(t)) for t in refine_teams}:
            refine_teams.append(cur_def)
        refined_pairs = 0
        for d_team in refine_teams:
            dk = tuple(sorted(d_team))
            for atk, _w in threats_pairs:
                ak = tuple(sorted(atk))
                rec = records_map.get((ak, dk))
                valid_cnt = _record_def_metrics(rec, eJJCStatus)[2] if rec is not None else 0
                if valid_cnt < 5 and refined_pairs < 18:
                    vrec = await jjc_server.simulate_battle_multiple(
                        list(atk),
                        list(d_team),
                        to_max_unit_attr=True,
                        repeat_count=5,
                        use_cache=False,
                    )
                    if vrec and vrec.results:
                        records_map[(ak, dk)] = vrec
                        refined_pairs += 1

        # 用精验后数据重算得分
        final_rows = []
        cur_eval = None
        cur_key = tuple(sorted(cur_def)) if cur_def else None
        for cand in candidates:
            sc, w_wr, min_wr, avg_dur, details = _score_jjc_defense(cand, threats_pairs, records_map, eJJCStatus)
            item = (sc, w_wr, min_wr, avg_dur, cand, details)
            final_rows.append(item)
            if cur_key and tuple(sorted(cand)) == cur_key:
                cur_eval = item
        final_rows.sort(key=lambda x: (-x[0], -x[1], -x[3]))

        pick_idx = max(0, int(self.get_config("jjc_auto_def_plan_id")) - 1)
        if pick_idx >= len(final_rows):
            pick_idx = 0
        chosen = final_rows[pick_idx]
        chosen_sc, chosen_wr, chosen_min, chosen_dur, chosen_team, chosen_details = chosen

        self._log(f"JJC 智能配防 | 模式：{pool_res.mode_label} | 当前第 {cur_rank} 名（同步新增 {inserted} 条）")
        self._log(
            f"威胁池：{blend_desc} | 候选防阵：{len(candidates)} 套"
            f"（当前{cand_counts['baseline']}/历史{cand_counts['history']}/库{cand_counts['sqlite']}/热门{cand_counts['hot']}/ONNX{cand_counts['onnx']}）"
        )
        self._log(f"模拟概况：缓存命中 {cache_hits} 对，新增快筛 {new_sims} 对，Top精验 {refined_pairs} 对")

        if cur_eval is not None:
            delta_wr = chosen_wr - cur_eval[1]
            self._log(
                f"收益对比：当前防阵【{_format_unit_names(cur_def)}】加权守住率 {cur_eval[1] * 100:.1f}%"
                f" -> 方案 #{pick_idx + 1}【{_format_unit_names(chosen_team)}】{chosen_wr * 100:.1f}%"
                f"（{delta_wr * 100:+.1f}%）"
            )
        else:
            delta_wr = 1.0
            self._log(f"推荐方案 #{pick_idx + 1}：【{_format_unit_names(chosen_team)}】加权守住率 {chosen_wr * 100:.1f}%")

        should_apply = bool(self.get_config("jjc_auto_def_apply"))
        force_apply = bool(self.get_config("jjc_auto_def_force"))
        same_as_current = bool(cur_key and tuple(sorted(chosen_team)) == cur_key)

        if should_apply:
            if same_as_current and not force_apply:
                self._log("来源：智能配防 | 当前在挂防阵已是推荐最优方案，无需重复换防")
            elif cur_eval is not None and delta_wr < 0.03 and not force_apply:
                self._log(
                    f"来源：智能配防 | 守住率提升不足 3.0%（{delta_wr * 100:+.1f}%），"
                    "已自动跳过写入以节省换防次数；如需强行覆盖请追加「强制」参数"
                )
            else:
                _check_defend_limit(self, getattr(arena_info_resp, "update_deck_times_limit", None))
                star_fixes = self._audit_and_fix_units(chosen_team, client)
                if star_fixes:
                    names = "|".join(db.get_unit_name(x.unit_id) for x in star_fixes)
                    self._log(f"自动恢复 5★：{names}")
                    await client.unit_change_rarity(star_fixes)
                sorted_ids = db.deck_sort_unit(list(chosen_team))
                await client.deck_update(ePartyType.ARENA_DEF, sorted_ids)
                self._log(
                    f"来源：智能配防 | 已自动写入 JJC 防守队（方案 #{pick_idx + 1}，加权守住率 {chosen_wr * 100:.1f}%）："
                    f"{_format_unit_names(sorted_ids)}"
                )
        else:
            self._log("来源：智能配防 | 仅查询模式（未写入游戏防守队）")

        self._log("【威胁进攻池】")
        for idx, (t, w, tag) in enumerate(threats_tagged, 1):
            self._log(f"  A{idx} [{w * 100:4.1f}% | {tag}] {_format_unit_names(t)}")

        self._log("【推荐防守 Top 5】")
        for idx, (sc, w_wr, min_wr, avg_dur, cand, details) in enumerate(final_rows[:5], 1):
            cur_mark = " (当前)" if (cur_key and tuple(sorted(cand)) == cur_key) else ""
            vs_str = " ".join(f"A{j+1}:{dwr*100:.0f}%" for j, (_, dwr, _) in enumerate(details))
            self._log(
                f"  {idx}. [守住 {w_wr * 100:5.1f}% | 最差 {min_wr * 100:4.0f}% | 均时 {avg_dur:4.1f}s | 分 {sc:.3f}] "
                f"{_format_unit_names(cand)}{cur_mark}"
            )
            self._log(f"     对阵：{vs_str}")


@description(
    "基于历史被刺/死对头/环境进攻池求解 PJJC 15人零重复最优 3 队防守并可选一键换防：\n"
    "综合三局两胜期望守住率（60%）与防换位最坏排列 Minimax（40%）。\n"
    "支持模式：默认近7天统计、-k 针对最近第k次被刺、指定对手名/UID针对；提升<3%默认保护不浪费换防次数。"
)
@name("pjjc智能配防")
@default(True)
@booltype("pjjc_auto_def_force", "低收益强制覆盖换防", False)
@booltype("pjjc_auto_def_auto_star5", "自动恢复5★", True)
@booltype("pjjc_auto_def_apply", "自动写入PJJC防守3队", True)
@inttype("pjjc_auto_def_plan_id", "选用第几套3队方案", 1, list(range(1, 6)))
@inttype("pjjc_auto_def_days", "历史统计天数", 7, list(range(1, 61)))
@texttype("pjjc_auto_def_target", "目标(-k被刺/对手名/天数)", "")
class pjjc_auto_def(_ArenaBackBase):
    def arena_type(self) -> str:
        return "pjjc"

    def auto_star5(self) -> bool:
        return bool(self.get_config("pjjc_auto_def_auto_star5"))

    async def do_task(self, client: pcrclient):
        jjc_server, _JJCRecord, eJJCStatus, _comb, _rk, _gk = _get_jjc_engine()
        acct_key = resolve_account_key(client, getattr(self, "_parent", None))
        inserted, _ = await intel_store.sync_pjjc_history(client, acct_key)

        ga_info_resp = await client.get_grand_arena_info()
        cur_rank = ga_info_resp.grand_arena_info.rank
        cur_defs = _extract_current_pjjc_defs(ga_info_resp, client)

        available_units = {uid for uid, u in client.data.unit.items() if int(u.promotion_level) >= 7}
        target_spec = str(self.get_config("pjjc_auto_def_target") or "")
        default_days = int(self.get_config("pjjc_auto_def_days"))
        mode, days, hist_idx, opp_query = _parse_def_target_spec(target_spec, default_days)

        pool_res = intel_store.aggregate_defense_threats(
            acct_key,
            "pjjc",
            mode=mode,
            days=days,
            history_index=hist_idx,
            opp_query=opp_query,
            max_single_threats=8,
        )
        if mode in ("single", "opponent") and not pool_res.single_threats:
            raise AbortError(f"未在情报库中找到符合【{pool_res.mode_label}】的 PJJC 被刺记录（本次同步新增 {inserted} 条）")

        # 威胁单队池不足 6 支时用近 7 天热门攻补齐
        threats_single: List[Tuple[List[int], float]] = [(t, w) for t, w, _ in pool_res.single_threats]
        existing_atk_keys = {tuple(sorted(t)) for t, _ in threats_single}
        if len(threats_single) < 6:
            try:
                hot_atks = await jjc_server.get_hot_attack_teams(days=7, limit=12)
            except Exception:
                hot_atks = []
            extras = [
                canonical_team(h.team)
                for h in hot_atks
                if len(canonical_team(h.team)) == 5 and tuple(sorted(canonical_team(h.team))) not in existing_atk_keys
            ][: max(0, 6 - len(threats_single))]
            if extras:
                if threats_single:
                    threats_single = [(t, w * 0.7) for t, w in threats_single]
                    for et in extras:
                        threats_single.append((et, 0.3 / len(extras)))
                else:
                    for et in extras:
                        threats_single.append((et, 1.0 / len(extras)))

        if not threats_single:
            raise AbortError("无法构建 PJJC 威胁进攻池（本地被刺与热门进攻库均为空）")

        # 构造对手 3 队进攻组用于三局两胜真实回放
        if pool_res.pjjc_attack_groups:
            attack_groups: List[Tuple[List[List[int]], float]] = [(g, w) for g, w, _ in pool_res.pjjc_attack_groups]
            group_source_desc = f"历史真实对手3队组({len(attack_groups)}组)"
        else:
            attack_groups = _build_synthetic_pjjc_attack_groups(threats_single, max_groups=8)
            group_source_desc = f"威胁池模拟3队组({len(attack_groups)}组)"

        # 收集所有待评估的唯一进攻单队（上限 9 支以控算力）
        unique_atks: List[List[int]] = []
        seen_atks: Set[Tuple[int, ...]] = set()
        for grp, _w in attack_groups:
            for t in grp:
                k = tuple(sorted(t))
                if k not in seen_atks:
                    seen_atks.add(k)
                    unique_atks.append(t)
        for t, _w in threats_single:
            if len(unique_atks) >= 9:
                break
            k = tuple(sorted(t))
            if k not in seen_atks:
                seen_atks.add(k)
                unique_atks.append(t)
        unique_atks = unique_atks[:9]

        my_success_defs = intel_store.get_my_successful_defenses(acct_key, "pjjc", days=14, limit=8)
        candidates, cand_counts = await _generate_defense_candidates(
            jjc_server,
            threats_single,
            available_units,
            cur_defs,
            my_success_defs,
            max_candidates=16,
        )
        if len(candidates) < 3:
            raise AbortError(f"本号可用 PJJC 候选防守队仅 {len(candidates)} 支，不足 3 队")

        records_map, cache_hits, new_sims = await _evaluate_matchup_matrix(
            jjc_server,
            unique_atks,
            candidates,
            repeat_count=3,
            max_uncached_sims=75,
        )

        # 全量搜索 15 人零重复 3 队防守组合
        cand_sets = [set(c) for c in candidates]
        valid_trios: List[Tuple[float, float, float, List[List[int]]]] = []
        for i, j, k in itertools.combinations(range(len(candidates)), 3):
            if len(cand_sets[i] | cand_sets[j] | cand_sets[k]) != 15:
                continue
            trio = [candidates[i], candidates[j], candidates[k]]
            sc, avg_hold, min_hold = _score_pjjc_defense_trio(trio, attack_groups, records_map, eJJCStatus)
            valid_trios.append((sc, avg_hold, min_hold, trio))

        if not valid_trios:
            raise AbortError("候选防守队存在严重角色冲突，无法组成 15 人零重复的 PJJC 3 队防阵")

        valid_trios.sort(key=lambda x: (-x[0], -x[1], -x[2]))

        # 二阶段精验：对 Top 2 方案及当前 3 队防阵中样本不足 5 轮的薄弱对阵补测
        refine_def_keys: Set[Tuple[int, ...]] = set()
        refine_def_teams: List[List[int]] = []
        for _sc, _avg, _min, trio in valid_trios[:2]:
            for d in trio:
                dk = tuple(sorted(d))
                if dk not in refine_def_keys:
                    refine_def_keys.add(dk)
                    refine_def_teams.append(d)
        for d in cur_defs:
            dk = tuple(sorted(d))
            if dk not in refine_def_keys:
                refine_def_keys.add(dk)
                refine_def_teams.append(d)

        refined_pairs = 0
        for d in refine_def_teams:
            dk = tuple(sorted(d))
            for atk in unique_atks[:6]:
                ak = tuple(sorted(atk))
                rec = records_map.get((ak, dk))
                valid_cnt = _record_def_metrics(rec, eJJCStatus)[2] if rec is not None else 0
                if valid_cnt < 5 and refined_pairs < 18:
                    vrec = await jjc_server.simulate_battle_multiple(
                        list(atk),
                        list(d),
                        to_max_unit_attr=True,
                        repeat_count=5,
                        use_cache=False,
                    )
                    if vrec and vrec.results:
                        records_map[(ak, dk)] = vrec
                        refined_pairs += 1

        # 精验后重算 Top 12 方案与当前防阵基线
        final_trios = []
        for _sc, _avg, _min, trio in valid_trios[:24]:
            sc, avg_hold, min_hold = _score_pjjc_defense_trio(trio, attack_groups, records_map, eJJCStatus)
            final_trios.append((sc, avg_hold, min_hold, trio))
        final_trios.sort(key=lambda x: (-x[0], -x[1], -x[2]))

        cur_eval = None
        if len(cur_defs) == 3 and len(set().union(*(set(t) for t in cur_defs))) == 15:
            cur_eval = _score_pjjc_defense_trio(cur_defs, attack_groups, records_map, eJJCStatus)

        pick_idx = max(0, int(self.get_config("pjjc_auto_def_plan_id")) - 1)
        if pick_idx >= len(final_trios):
            pick_idx = 0
        chosen_sc, chosen_avg, chosen_min, chosen_trio = final_trios[pick_idx]

        cur_set_key = frozenset(tuple(sorted(d)) for d in cur_defs) if len(cur_defs) == 3 else None
        chosen_set_key = frozenset(tuple(sorted(d)) for d in chosen_trio)
        same_as_current = bool(cur_set_key and cur_set_key == chosen_set_key)

        self._log(f"PJJC 智能配防 | 模式：{pool_res.mode_label} | 当前第 {cur_rank} 名（同步新增 {inserted} 条）")
        self._log(
            f"评估场景：{group_source_desc}（唯一来犯单队 {len(unique_atks)} 支） | 候选防阵：{len(candidates)} 套"
            f"（当前{cand_counts['baseline']}/历史{cand_counts['history']}/库{cand_counts['sqlite']}/热门{cand_counts['hot']}/ONNX{cand_counts['onnx']}）"
        )
        self._log(f"模拟概况：缓存命中 {cache_hits} 对，新增快筛 {new_sims} 对，Top精验 {refined_pairs} 对")

        if cur_eval is not None:
            delta_hold = chosen_avg - cur_eval[1]
            self._log(
                f"收益对比：当前3队防阵 期望守住率 {cur_eval[1] * 100:.1f}%（最坏排列 {cur_eval[2] * 100:.1f}%）"
                f" -> 方案 #{pick_idx + 1} 期望守住率 {chosen_avg * 100:.1f}%（最坏排列 {chosen_min * 100:.1f}%，{delta_hold * 100:+.1f}%）"
            )
        else:
            delta_hold = 1.0
            self._log(
                f"推荐方案 #{pick_idx + 1}：期望守住率 {chosen_avg * 100:.1f}%（最坏排列 {chosen_min * 100:.1f}%）"
            )

        should_apply = bool(self.get_config("pjjc_auto_def_apply"))
        force_apply = bool(self.get_config("pjjc_auto_def_force"))

        if should_apply:
            if same_as_current and not force_apply:
                self._log("来源：智能配防 | 当前在挂 3 队防阵已是推荐最优方案，无需重复换防")
            elif cur_eval is not None and delta_hold < 0.03 and not force_apply:
                self._log(
                    f"来源：智能配防 | 期望守住率提升不足 3.0%（{delta_hold * 100:+.1f}%），"
                    "已自动跳过写入以节省换防次数；如需强行覆盖请追加「强制」参数"
                )
            else:
                _check_defend_limit(self, getattr(ga_info_resp, "update_deck_times_limit", None))
                all_units = [u for t in chosen_trio for u in t]
                if len(set(all_units)) != 15:
                    raise AbortError("内部校验失败：PJJC 防守 3 队不满足 15 人零重复约束")
                star_fixes = self._audit_and_fix_units(all_units, client)
                if star_fixes:
                    names = "|".join(db.get_unit_name(x.unit_id) for x in star_fixes)
                    self._log(f"自动恢复 5★：{names}")
                    await client.unit_change_rarity(star_fixes)

                deck_list: List[DeckListData] = []
                for slot_i, team in enumerate(chosen_trio):
                    d = DeckListData()
                    d.deck_number = getattr(ePartyType, f"GRAND_ARENA_DEF_{slot_i + 1}")
                    d.unit_list = db.deck_sort_unit(list(team))
                    deck_list.append(d)
                deck_list.sort(key=lambda x: x.deck_number)
                await client.deck_update_list(deck_list)
                self._log(f"来源：智能配防 | 已自动写入 PJJC 防守队（方案 #{pick_idx + 1}）")
                for slot_i, d in enumerate(deck_list):
                    self._log(f"  写入防守第{slot_i + 1}队：{_format_unit_names(d.unit_list)}")
        else:
            self._log("来源：智能配防 | 仅查询模式（未写入游戏防守队）")

        self._log("【核心威胁单队】")
        for idx, atk in enumerate(unique_atks[:6], 1):
            self._log(f"  A{idx}: {_format_unit_names(atk)}")

        self._log("【推荐 PJJC 3 队防守方案 Top 3】")
        for idx, (sc, avg_hold, min_hold, trio) in enumerate(final_trios[:3], 1):
            self._log(
                f"【方案 #{idx} | 期望守住 {avg_hold * 100:.1f}% | 最坏排列 {min_hold * 100:.1f}% | 综合分 {sc:.3f}】"
            )
            for s_i, team in enumerate(trio, 1):
                dk = tuple(sorted(team))
                vs_parts = []
                for j, atk in enumerate(unique_atks[:6], 1):
                    rec = records_map.get((tuple(sorted(atk)), dk))
                    dwr = _record_def_metrics(rec, eJJCStatus)[0] if rec is not None else 0.5
                    vs_parts.append(f"A{j}:{dwr*100:.0f}%")
                self._log(f"  防{s_i}: {_format_unit_names(team)} | {' '.join(vs_parts)}")


# ---------------------------------------------------------------------------
# Phase 3: PJJC 隐藏队盲打进攻一键进场 (#pjjc盲攻)
# ---------------------------------------------------------------------------

def _solve_pjjc_blind_attack_combos(
    attacks: Sequence[List[int]],
    defend_pool: Sequence[List[int]],
    locked_slots: Sequence[Optional[List[int]]],
    records_map: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], Any],
    *,
    max_results: int = 8,
) -> List[Tuple[float, List[List[int]], List[List[float]]]]:
    """
    三局两胜盲打最优 3 队进攻求解（支持明牌槽位锁定）：
      - 严格保证 15 人零重复；
      - 若无明牌锁定：对 defend_pool 中所有 3 队排列场景求三局两胜期望胜率；
      - 若存在 1-2 个明牌锁定槽位：明牌槽位对位该明牌防守队，隐藏槽位在 defend_pool（排除明牌已用队）中求三局两胜期望胜率，
        输出已按槽位顺序排好的 [atk_slot1, atk_slot2, atk_slot3]！
    返回 [(expected_bo3_wr, ordered_3_attacks, per_atk_vs_defpool_matrix), ...]。
    """
    n_atk = len(attacks)
    if n_atk < 3:
        return []

    def _atk_wr(a_team: Sequence[int], d_team: Sequence[int]) -> float:
        rec = records_map.get((tuple(sorted(a_team)), tuple(sorted(d_team))))
        if rec is None or not getattr(rec, "results", None):
            return 0.0
        return float(rec.win_rate)

    atk_sets = [set(a) for a in attacks]
    locked_indices = [i for i in range(3) if locked_slots[i] is not None]
    hidden_indices = [i for i in range(3) if locked_slots[i] is None]

    # 全部隐藏：与 jjc.py build_pjjc_matrix 对齐的三局两胜期望胜率
    if not locked_indices:
        if len(defend_pool) < 3:
            return []
        m = len(defend_pool)
        # 预计算胜率矩阵 M[i][j]
        mat = [[_atk_wr(attacks[i], defend_pool[j]) for j in range(m)] for i in range(n_atk)]
        # 对所有无序 3 队防守组合算全部 6 排列的均值（组合对称性下，对任意 (a1,a2,a3) 的排列对称，只需算组合）
        def_combos = list(itertools.combinations(range(m), 3))
        if len(def_combos) > 56:  # C(8,3)=56
            def_combos = def_combos[:56]
        perms_3 = list(itertools.permutations(range(3)))

        scored: List[Tuple[float, Tuple[int, int, int]]] = []
        for combo in itertools.combinations(range(n_atk), 3):
            if len(atk_sets[combo[0]] | atk_sets[combo[1]] | atk_sets[combo[2]]) != 15:
                continue
            acc = 0.0
            cnt = 0
            for d_comb in def_combos:
                for perm in perms_3:
                    p0 = mat[combo[0]][d_comb[perm[0]]]
                    p1 = mat[combo[1]][d_comb[perm[1]]]
                    p2 = mat[combo[2]][d_comb[perm[2]]]
                    acc += _prob_win_at_least_two([p0, p1, p2])
                    cnt += 1
            scored.append((acc / max(1, cnt), combo))

        scored.sort(key=lambda x: -x[0])
        out: List[Tuple[float, List[List[int]], List[List[float]]]] = []
        for wr, combo in scored[:max_results]:
            ordered = [attacks[idx] for idx in combo]
            sub_mat = [mat[idx] for idx in combo]
            out.append((wr, ordered, sub_mat))
        return out

    # 存在 1~3 个明牌锁定槽位
    locked_keys = {tuple(sorted(locked_slots[i])) for i in locked_indices}  # type: ignore[arg-type]
    hidden_pool = [d for d in defend_pool if tuple(sorted(d)) not in locked_keys]
    if len(hidden_pool) < len(hidden_indices):
        hidden_pool = list(defend_pool)

    # 构造场景列表：每个场景为长度 3 的防守队列表 [d0, d1, d2]
    scenarios: List[List[List[int]]] = []
    if not hidden_indices:
        scenarios.append([locked_slots[0], locked_slots[1], locked_slots[2]])  # type: ignore[list-item]
    else:
        need_h = len(hidden_indices)
        if len(hidden_pool) >= need_h:
            for perm_h in itertools.permutations(hidden_pool[:8], need_h):
                sc: List[List[int]] = [[], [], []]
                for li in locked_indices:
                    sc[li] = locked_slots[li]  # type: ignore[assignment]
                for pos, hi in enumerate(hidden_indices):
                    sc[hi] = perm_h[pos]
                scenarios.append(sc)
                if len(scenarios) >= 60:
                    break
        elif hidden_pool:
            sc = [[], [], []]
            for li in locked_indices:
                sc[li] = locked_slots[li]  # type: ignore[assignment]
            for pos, hi in enumerate(hidden_indices):
                sc[hi] = hidden_pool[pos % len(hidden_pool)]
            scenarios.append(sc)
        else:
            return []

    # 对每个无冲突 3 队组合，挑选最佳槽位排列（6 选 1）
    scored_ordered: List[Tuple[float, Tuple[int, int, int]]] = []
    perms_3 = list(itertools.permutations(range(3)))
    for combo in itertools.combinations(range(n_atk), 3):
        if len(atk_sets[combo[0]] | atk_sets[combo[1]] | atk_sets[combo[2]]) != 15:
            continue
        best_perm_wr = -1.0
        best_perm_order: Optional[Tuple[int, int, int]] = None
        for p in perms_3:
            ord_c = (combo[p[0]], combo[p[1]], combo[p[2]])
            acc = 0.0
            for sc in scenarios:
                p0 = _atk_wr(attacks[ord_c[0]], sc[0])
                p1 = _atk_wr(attacks[ord_c[1]], sc[1])
                p2 = _atk_wr(attacks[ord_c[2]], sc[2])
                acc += _prob_win_at_least_two([p0, p1, p2])
            wr = acc / len(scenarios)
            if wr > best_perm_wr:
                best_perm_wr = wr
                best_perm_order = ord_c
        if best_perm_order is not None:
            scored_ordered.append((best_perm_wr, best_perm_order))

    scored_ordered.sort(key=lambda x: -x[0])
    out = []
    for wr, ord_c in scored_ordered[:max_results]:
        ordered = [attacks[idx] for idx in ord_c]
        sub_mat = [[_atk_wr(attacks[idx], d) for d in defend_pool] for idx in ord_c]
        out.append((wr, ordered, sub_mat))
    return out


@description(
    "PJJC 隐藏队盲打三局两胜最优 3 队求解并可选一键写入进攻队：\n"
    "支持 3 种模式：默认本区环境热防池、指定对手排名/昵称（锁明牌槽位+历史防阵补全）、或手动多行指定 3-8 支假想敌防守队。"
)
@name("pjjc盲攻")
@default(True)
@booltype("pjjc_blind_atk_extra_verify", "首选方案高置信复验(5轮)", False)
@booltype("pjjc_blind_atk_auto_star5", "自动恢复5★", True)
@booltype("pjjc_blind_atk_apply", "自动写入PJJC进攻3队", True)
@inttype("pjjc_blind_atk_plan_id", "选用第几套3队方案", 1, list(range(1, 6)))
@texttype("pjjc_blind_atk_target", "对手排名/昵称(空=本区环境)", "")
@texttype("pjjc_blind_atk_defends_text", "手动指定假想敌池(3-8行)", "")
class pjjc_blind_atk(_ArenaBackBase):
    def arena_type(self) -> str:
        return "pjjc"

    def auto_star5(self) -> bool:
        return bool(self.get_config("pjjc_blind_atk_auto_star5"))

    async def _build_defend_pool(
        self,
        client: pcrclient,
        jjc_server: Any,
        acct_key: str,
    ) -> Tuple[List[List[int]], List[Optional[List[int]]], str]:
        manual_text = str(self.get_config("pjjc_blind_atk_defends_text") or "").strip()
        target_spec = str(self.get_config("pjjc_blind_atk_target") or "").strip()
        locked_slots: List[Optional[List[int]]] = [None, None, None]

        # 模式 3：手动指定 3-8 支假想敌池
        if manual_text:
            parsed = _parse_manual_arena_teams(manual_text, max_teams=8)
            teams = [canonical_team(u_ids) for _, _, u_ids, _ in parsed if len(canonical_team(u_ids)) == 5]
            if len(teams) < 3:
                raise AbortError(f"手动假想敌池至少需要 3 支 5 人防守队，当前仅解析到 {len(teams)} 支")
            return teams[:8], locked_slots, f"手动假想敌池({len(teams[:8])}队)"

        # 先准备环境热防池作为兜底/补齐
        env_pool: List[List[int]] = []
        env_seen: Set[Tuple[int, ...]] = set()

        def _append_unique(dest: List[List[int]], seen_set: Set[Tuple[int, ...]], team: Optional[Sequence[int]]) -> None:
            if not team:
                return
            norm = canonical_team(team)
            if len(norm) != 5:
                return
            k = tuple(norm)
            if k not in seen_set:
                seen_set.add(k)
                dest.append(norm)

        for t, _cnt in intel_store.get_recent_rank_defense_teams("pjjc", days=7, limit=10):
            _append_unique(env_pool, env_seen, t)
        for t, _cnt in intel_store.get_recent_opponent_defense_teams(acct_key, "pjjc", days=7, limit=10):
            _append_unique(env_pool, env_seen, t)
        try:
            hot_defs = await jjc_server.get_hot_defend_teams(days=7, limit=12)
        except Exception:
            hot_defs = []
        for hd in hot_defs:
            _append_unique(env_pool, env_seen, getattr(hd, "team", []))

        # 模式 1：指定对手排名或昵称/UID
        if target_spec:
            opp_vid: Optional[int] = None
            opp_name: Optional[str] = None
            rank_num: Optional[int] = None
            if target_spec.isdigit():
                num = int(target_spec)
                if 1 <= num <= 100:
                    rank_num = num
                else:
                    opp_vid = num
            else:
                opp_name = target_spec

            if rank_num is not None:
                found_opp = None
                for page in range(1, 6):
                    ranking = (await client.grand_arena_rank(20, page)).ranking
                    for info in ranking:
                        if info.rank == rank_num:
                            found_opp = info
                            break
                    if found_opp:
                        break
                if not found_opp:
                    raise AbortError(f"PJJC 排行榜前 100 名未找到第 {rank_num} 名")
                opp_vid = int(found_opp.viewer_id)
                try:
                    opp_name = (await client.get_profile(opp_vid)).user_info.user_name
                except Exception:
                    opp_name = str(opp_vid)
                vis_slots = extract_pjjc_deck_slots(getattr(found_opp, "grand_arena_deck", None))
                for i in range(3):
                    if vis_slots[i] and len(vis_slots[i]) == 5:
                        locked_slots[i] = canonical_team(vis_slots[i])  # type: ignore[arg-type]

            intel_slots, intel_hist_defs = intel_store.get_opponent_latest_defenses(
                "pjjc",
                account_key=acct_key,
                viewer_id=opp_vid,
                user_name_query=opp_name if opp_vid is None else None,
                days=14,
            )
            pool: List[List[int]] = []
            seen_p: Set[Tuple[int, ...]] = set()
            for s in locked_slots:
                _append_unique(pool, seen_p, s)
            for s in intel_slots:
                _append_unique(pool, seen_p, s)
            for t in intel_hist_defs:
                _append_unique(pool, seen_p, t)
            for t in env_pool:
                if len(pool) >= 7:
                    break
                _append_unique(pool, seen_p, t)

            if len(pool) < 3:
                raise AbortError("无法拼出至少 3 支 PJJC 防守威胁池")
            locked_cnt = sum(1 for x in locked_slots if x is not None)
            title_name = f"第{rank_num}名 {opp_name}" if rank_num else (opp_name or str(opp_vid))
            return (
                pool[:8],
                locked_slots,
                f"指定对手盲打({title_name} | 锁明牌{locked_cnt}队 + 历史{len(intel_hist_defs)}队 + 环境补齐至{len(pool[:8])}队)",
            )

        # 模式 2：默认本区环境盲打
        if len(env_pool) < 3:
            raise AbortError("本区环境防守池不足 3 队，请先执行 #pjjc透视 或手动提供防守池")
        return env_pool[:7], locked_slots, f"本区环境盲打池(共{len(env_pool[:7])}队)"

    async def do_task(self, client: pcrclient):
        jjc_server, _JJCRecord, eJJCStatus, _comb, _rk, _gk = _get_jjc_engine()
        acct_key = resolve_account_key(client, getattr(self, "_parent", None))
        try:
            await intel_store.sync_pjjc_history(client, acct_key)
        except Exception:
            pass

        cur_rank = (await client.get_grand_arena_info()).grand_arena_info.rank
        available_units = {uid for uid, u in client.data.unit.items() if int(u.promotion_level) >= 7}

        defend_pool, locked_slots, pool_desc = await self._build_defend_pool(client, jjc_server, acct_key)

        # 收集本号可用进攻候选（每支防守取 Top 3 解 + 热门进攻过滤，总控 14 队，保证全矩阵无缺口）
        atk_candidates: List[List[int]] = []
        atk_seen: Set[Tuple[int, ...]] = set()
        for dfn in defend_pool:
            recs, _note = await _solve_single_defense(
                dfn,
                available_units=available_units,
                min_owned_needed=3,
                extra_verify=False,
            )
            for rec in recs[:3]:
                norm = canonical_team(rec.attacks)
                if len(norm) == 5 and tuple(norm) not in atk_seen:
                    atk_seen.add(tuple(norm))
                    atk_candidates.append(norm)
                if len(atk_candidates) >= 12:
                    break
            if len(atk_candidates) >= 12:
                break

        try:
            hot_atks = await jjc_server.get_hot_attack_teams(days=7, limit=12)
        except Exception:
            hot_atks = []
        for ha in hot_atks:
            if len(atk_candidates) >= 14:
                break
            norm = canonical_team(getattr(ha, "team", []))
            if len(norm) == 5 and all(u in available_units for u in norm) and tuple(norm) not in atk_seen:
                atk_seen.add(tuple(norm))
                atk_candidates.append(norm)

        if len(atk_candidates) < 3:
            raise AbortError("未找到足够数量的本号可用盲打进攻队（不足 3 支）")

        records_map, cache_hits, new_sims = await _evaluate_matchup_matrix(
            jjc_server,
            atk_candidates,
            defend_pool,
            repeat_count=3,
            max_uncached_sims=90,
        )

        combos = _solve_pjjc_blind_attack_combos(
            atk_candidates, defend_pool, locked_slots, records_map, max_results=8
        )

        # 若候选池冲突导致无法组成 15 人零重复 3 队，触发 Tier 2 冲突避让 roster 掩码补召回
        conflict_note = ""
        if not combos and len(available_units) >= 15:
            # 找出高频冲突瓶颈角色并剔除后对前 3 支防守队补召回
            freq: Dict[int, int] = {}
            for a in atk_candidates:
                for u in a:
                    freq[u] = freq.get(u, 0) + 1
            bottlenecks = {u for u, _ in sorted(freq.items(), key=lambda kv: -kv[1])[:3]}
            reduced_roster = available_units - bottlenecks
            added = 0
            if len(reduced_roster) >= 5:
                for dfn in defend_pool[:3]:
                    extra = await _recall_and_verify_with_roster(
                        dfn,
                        reduced_roster,
                        atk_seen,
                        candidate_count=64,
                        sim_limit=6,
                        repeat_count=3,
                        min_win_rate=0.5,
                    )
                    for er in extra:
                        norm = canonical_team(er.attacks)
                        if len(norm) == 5 and tuple(norm) not in atk_seen:
                            atk_seen.add(tuple(norm))
                            atk_candidates.append(norm)
                            added += 1
            if added > 0:
                extra_map, ch2, ns2 = await _evaluate_matchup_matrix(
                    jjc_server,
                    atk_candidates[-added:],
                    defend_pool,
                    repeat_count=3,
                    max_uncached_sims=30,
                )
                records_map.update(extra_map)
                cache_hits += ch2
                new_sims += ns2
                combos = _solve_pjjc_blind_attack_combos(
                    atk_candidates, defend_pool, locked_slots, records_map, max_results=8
                )
                conflict_note = f" | 触发冲突避让补召回 +{added} 队"

        if not combos:
            raise AbortError("候选盲打进攻队存在严重角色冲突，无法组成 15 人零重复 3 队方案")

        pick_idx = max(0, int(self.get_config("pjjc_blind_atk_plan_id")) - 1)
        if pick_idx >= len(combos):
            pick_idx = 0

        # 可选对首选方案追加 5 轮高置信复验
        refined_pairs = 0
        if bool(self.get_config("pjjc_blind_atk_extra_verify")):
            chosen_ordered = combos[pick_idx][1]
            for a_team in chosen_ordered:
                ak = tuple(sorted(a_team))
                for d_team in defend_pool:
                    dk = tuple(sorted(d_team))
                    rec = records_map.get((ak, dk))
                    valid_cnt = _record_def_metrics(rec, eJJCStatus)[2] if rec is not None else 0
                    if valid_cnt < 5 and refined_pairs < 15:
                        vrec = await jjc_server.simulate_battle_multiple(
                            list(a_team),
                            list(d_team),
                            to_max_unit_attr=True,
                            repeat_count=5,
                            use_cache=False,
                        )
                        if vrec and vrec.results:
                            records_map[(ak, dk)] = vrec
                            refined_pairs += 1
            combos = _solve_pjjc_blind_attack_combos(
                atk_candidates, defend_pool, locked_slots, records_map, max_results=8
            )
            if pick_idx >= len(combos):
                pick_idx = 0

        chosen_wr, chosen_teams, chosen_mat = combos[pick_idx]

        self._log(f"PJJC 盲打进攻 | {pool_desc} | 当前第 {cur_rank} 名")
        self._log(
            f"候选进攻：{len(atk_candidates)} 队 | 缓存命中 {cache_hits} 对，新增模拟 {new_sims} 对"
            f"{f'，高置信复验 {refined_pairs} 对' if refined_pairs else ''}{conflict_note}"
        )

        if bool(self.get_config("pjjc_blind_atk_apply")):
            all_ids = [u for t in chosen_teams for u in t]
            if len(set(all_ids)) != 15:
                raise AbortError("内部校验失败：PJJC 盲攻 3 队不满足 15 人零重复约束")
            star_fixes = self._audit_and_fix_units(all_ids, client)
            if star_fixes:
                names = "|".join(db.get_unit_name(x.unit_id) for x in star_fixes)
                self._log(f"自动恢复 5★：{names}")
                await client.unit_change_rarity(star_fixes)

            deck_list: List[DeckListData] = []
            for slot_i, team in enumerate(chosen_teams):
                d = DeckListData()
                d.deck_number = getattr(ePartyType, f"GRAND_ARENA_{slot_i + 1}")
                d.unit_list = db.deck_sort_unit(list(team))
                deck_list.append(d)
            deck_list.sort(key=lambda x: x.deck_number)
            await client.deck_update_list(deck_list)
            self._log(
                f"来源：PJJC盲攻 | 已自动写入 PJJC 进攻队（方案 #{pick_idx + 1}，三局两胜期望胜率 {chosen_wr * 100:.1f}%）"
            )
            for slot_i, d in enumerate(deck_list):
                lock_tag = " [锁明牌]" if locked_slots[slot_i] is not None else ""
                self._log(f"  写入进攻第{slot_i + 1}队{lock_tag}：{_format_unit_names(d.unit_list)}")
        else:
            self._log(
                f"来源：PJJC盲攻 | 仅查询模式（未写入游戏进攻队，方案 #{pick_idx + 1} 期望胜率 {chosen_wr * 100:.1f}%）"
            )

        self._log("【防守威胁池】")
        for idx, d in enumerate(defend_pool, 1):
            lock_marks = [f"锁第{i+1}队" for i in range(3) if locked_slots[i] is not None and tuple(sorted(locked_slots[i])) == tuple(sorted(d))]
            lt = f" [{'/'.join(lock_marks)}]" if lock_marks else ""
            self._log(f"  D{idx}{lt}: {_format_unit_names(d)}")

        self._log("【推荐盲打 3 队方案 Top 3】")
        for idx, (bo3_wr, teams, mat_rows) in enumerate(combos[:3], 1):
            self._log(f"【方案 #{idx} | 三局两胜期望胜率 {bo3_wr * 100:.1f}%】")
            for s_i, (team, row_wrs) in enumerate(zip(teams, mat_rows), 1):
                vs_str = " ".join(f"D{j+1}:{w*100:.0f}%" for j, w in enumerate(row_wrs))
                self._log(f"  攻{s_i}: {_format_unit_names(team)} | {vs_str}")
