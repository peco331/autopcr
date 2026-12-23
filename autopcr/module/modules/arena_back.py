"""
竞技场增强工具套件（基于本机 jjc_server + mzq-server 实时胜率模拟）。

包含 10 个单次工具模块（均不自动发起战斗/结算，仅查询榜单/历史、实时模拟解阵与更新编队）：
  - jjc_back: JJC 回刺查询（Box 过滤 + Roster 掩码补测 + MZQ 实时胜率 + 自动写进攻队）
  - pjjc_back: PJJC 回刺查询（三层渐进求解：全量缓存组合 -> 冲突避让 Roster 掩码补解 -> 三局两胜弃一队降级 + 自动写 3 队进攻）
  - jjc_set_atk / jjc_set_def: 手动直接写入 JJC 进攻/防守队（对齐一键编队语法 + 战前练度自检 + 防守限次预检）
  - pjjc_set_atk / pjjc_set_def: 手动直接写入 PJJC 进攻/防守 3 队（支持 1-3 队按槽位覆盖 + 跨队防重校验 + 战前练度自检 + 防守限次预检）
  - pjjc_def_shuffle_team: PJJC 防守阵容随机错排（带官方换防次数上限检查）
  - pjjc_atk_shuffle_team: PJJC 进攻阵容随机错排
  - jjc_info: JJC 前 51 名透视（默认开启本地缓存）
  - pjjc_info: PJJC 前 51 名透视（默认开启本地缓存）
"""

from __future__ import annotations

import asyncio
from collections import Counter
from datetime import datetime
import itertools
import os
import random
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from ...core.apiclient import apiclient
from ...core.pcrclient import pcrclient
from ...db.database import db
from ...model.common import (
    ChangeRarityUnit,
    DeckListData,
    GrandArenaHistoryDetailInfo,
    GrandArenaHistoryInfo,
    GrandArenaSearchOpponent,
    ProfileUserInfo,
    RankingSearchOpponent,
    VersusResult,
    VersusResultDetail,
)
from ...model.enums import ePartyType
from ...model.error import AbortError
from ...util.pcr_data import get_id_from_name
from ..config import booltype, inttype, singlechoice, texttype
from ..modulebase import Module, default, description, name
from .arena_intel_store import (
    BattleRecord,
    extract_jjc_deck,
    extract_pjjc_deck_slots,
    intel_store,
    is_my_win,
    resolve_account_key,
)


def _get_jjc_engine():
    """延迟加载 jjc_server 并确保指向配置的 mzq-server 地址，避免启动阶段循环导入。"""
    from ...jjc_server.jjc import (
        JJCRecord,
        combine_pjjc_attack,
        eJJCStatus,
        instance as jjc_server,
        recommendation_group_rank_key,
        recommendation_rank_key,
    )

    sim_url = os.getenv("AUTOPCR_JJC_SIMULATOR_URL", "http://mzq-server:8080")
    if getattr(jjc_server, "_simulator_url", None) != sim_url:
        jjc_server.configure_simulator(sim_url)
    return (
        jjc_server,
        JJCRecord,
        eJJCStatus,
        combine_pjjc_attack,
        recommendation_rank_key,
        recommendation_group_rank_key,
    )


def _norm_unit_id(uid: int) -> int:
    return uid if uid > 100000 else uid * 100 + 1


def _format_unit_names(units: Sequence[int]) -> str:
    return " ".join(db.get_unit_name(uid) for uid in db.deck_sort_unit(list(units)))


def _format_record_line(idx: int, record: Any) -> str:
    return f"{idx}. [{record.win_rate * 100:5.1f}%] {record.description(include_attack=True, include_defend=False)}"


def _group_rank_key(group: Sequence[Any]) -> Tuple[float, float, float]:
    """按等权平均胜率降序、最弱单队胜率降序、平均胜场耗时升序排列多队方案。"""
    if not group:
        return (0.0, 0.0, float("inf"))
    wrs = [float(r.win_rate) for r in group]
    avg_wr = sum(wrs) / len(wrs)
    min_wr = min(wrs)
    win_durs = [
        float(res.duration)
        for r in group
        for res in (getattr(r, "results", None) or [])
        if int(getattr(res, "result", -1)) == 0
    ]
    avg_dur = sum(win_durs) / len(win_durs) if win_durs else float("inf")
    return (-avg_wr, -min_wr, avg_dur)


def _combine_non_overlapping(
    per_slot_recs: Sequence[Sequence[Any]],
    *,
    max_per_slot: int = 64,
    max_results: int = 32,
    max_visits: int = 200_000,
) -> List[List[Any]]:
    """
    带胜率上界剪枝的多队零冲突组合搜索（支持全量 64 候选，避免 [:12] 过早截断漏解）。
    每队输入列表默认已按单队胜率降序排列。
    """
    k = len(per_slot_recs)
    if k == 0:
        return []
    slots = [list(recs[:max_per_slot]) for recs in per_slot_recs]
    if any(not s for s in slots):
        return []

    slot_sets = [[frozenset(r.attacks) for r in s] for s in slots]
    slot_wrs = [[float(r.win_rate) for r in s] for s in slots]
    suffix_max_wr = [0.0] * (k + 1)
    for d in range(k - 1, -1, -1):
        suffix_max_wr[d] = suffix_max_wr[d + 1] + max(slot_wrs[d])

    best: List[Tuple[Tuple[float, float, float], List[Any]]] = []
    chosen: List[Any] = []
    visits = 0

    def _dfs(depth: int, used: Set[int], wr_sum: float) -> None:
        nonlocal visits
        if visits >= max_visits:
            return
        if depth == k:
            key = _group_rank_key(chosen)
            if len(best) < max_results or key < best[-1][0]:
                best.append((key, list(chosen)))
                best.sort(key=lambda item: item[0])
                if len(best) > max_results:
                    best.pop()
            return

        if len(best) >= max_results:
            worst_wr_sum = (-best[-1][0][0]) * k
            if wr_sum + suffix_max_wr[depth] < worst_wr_sum - 1e-9:
                return

        recs_d = slots[depth]
        sets_d = slot_sets[depth]
        wrs_d = slot_wrs[depth]
        rem_max = suffix_max_wr[depth + 1]

        for idx, rec in enumerate(recs_d):
            visits += 1
            if visits > max_visits:
                break
            if len(best) >= max_results:
                worst_wr_sum = (-best[-1][0][0]) * k
                if wr_sum + wrs_d[idx] + rem_max < worst_wr_sum - 1e-9:
                    # recs_d 按胜率降序排列，后续候选的胜率更低，直接剪枝
                    break
            aset = sets_d[idx]
            if used & aset:
                continue
            chosen.append(rec)
            _dfs(depth + 1, used | aset, wr_sum + wrs_d[idx])
            chosen.pop()

    _dfs(0, set(), 0.0)
    return [grp for _key, grp in best]


def _dedup_and_rank(records: Sequence[Any], rank_key: Any) -> List[Any]:
    dedup: Dict[Tuple[int, ...], Any] = {}
    for r in records:
        key = tuple(sorted(r.attacks))
        if key not in dedup or rank_key(r) < rank_key(dedup[key]):
            dedup[key] = r
    return sorted(dedup.values(), key=rank_key)


async def _recall_and_verify_with_roster(
    defend_norm: Sequence[int],
    allowed_units: Optional[Set[int]],
    existing_keys: Set[Tuple[int, ...]],
    *,
    candidate_count: int = 96,
    sim_limit: int = 10,
    repeat_count: int = 5,
    min_win_rate: float = 0.6,
) -> List[Any]:
    """
    利用 ONNX 生成器的原生 roster 掩码定向召回候选阵容，经 Critic 排序后送 MZQ 实时模拟验算。
    """
    (
        jjc_server,
        _JJCRecord,
        eJJCStatus,
        _combine,
        recommendation_rank_key,
        _group_key,
    ) = _get_jjc_engine()

    def _run_onnx_recall() -> List[List[int]]:
        with jjc_server._model_inference_lock:
            mm = jjc_server.model_manager
            if not mm.load_if_available():
                return []
            if not mm.supports_team(defend_norm) or mm.vocabulary is None:
                return []

            roster_arg: Optional[List[int]] = None
            if allowed_units is not None:
                # 仅使用模型词表内已训练角色，避免向共享模型注入随机初始化的新角色向量
                roster_arg = [u for u in sorted(allowed_units) if mm.vocabulary.contains(u)]
                if len(roster_arg) < 5:
                    return []

            try:
                generated = mm.recall(
                    list(defend_norm),
                    "fast_attack",
                    roster=roster_arg,
                    candidate_count=candidate_count,
                    generation_batch_size=min(64, candidate_count),
                )
            except (RuntimeError, ValueError):
                return []

            filtered: List[Tuple[int, ...]] = []
            seen: Set[Tuple[int, ...]] = set(existing_keys)
            for cand in generated:
                canon = tuple(sorted(int(u) for u in cand))
                if len(canon) != 5 or canon in seen:
                    continue
                if allowed_units is not None and not all(u in allowed_units for u in canon):
                    continue
                seen.add(canon)
                filtered.append(canon)

            if not filtered:
                return []

            _probs, scores = mm.rank(filtered, list(defend_norm), "fast_attack")
            order = scores.argsort()[::-1][:sim_limit].tolist()
            return [list(filtered[i]) for i in order]

    top_cands = await asyncio.to_thread(_run_onnx_recall)
    if not top_cands:
        return []

    extra_recs = await jjc_server.simulate_battle_batch_single_enemy(
        top_cands,
        list(defend_norm),
        to_max_unit_attr=True,
        repeat_count=repeat_count,
        use_cache=True,
    )
    winners: List[Any] = []
    for er in extra_recs:
        er.results = [x for x in er.results if x.result != eJJCStatus.UNKNOWN]
        if er.results and er.win_rate >= min_win_rate:
            winners.append(er)
    return _dedup_and_rank(winners, recommendation_rank_key)


async def _solve_single_defense(
    defend: Sequence[int],
    available_units: Optional[Set[int]],
    min_owned_needed: int = 4,
    extra_verify: bool = False,
) -> Tuple[List[Any], str]:
    """
    三层求解单支防守队：
      1) jjc_server.get_attack_recommendations(defend)（SQLite 缓存 + ONNX + MZQ 模拟）
      2) 按本账号可用 Box 过滤；若可用解不足 min_owned_needed，先走 roster 掩码 ONNX 补测，再兜底历史相似召回
      3) 可选对 Top 3 追加 5 轮高置信度 MZQ 复验
    """
    (
        jjc_server,
        _JJCRecord,
        eJJCStatus,
        _combine,
        recommendation_rank_key,
        _group_key,
    ) = _get_jjc_engine()

    defend_norm = [_norm_unit_id(int(u)) for u in defend if int(u) > 100]
    if not defend_norm:
        return [], "空防守队"

    recs = await jjc_server.get_attack_recommendations(defend_norm)

    def _is_usable(rec) -> bool:
        if available_units is None:
            return True
        return all(uid in available_units for uid in rec.attacks)

    usable = [r for r in recs if _is_usable(r)]
    note = f"主引擎命中 {len(usable)}/{len(recs)} 队"

    # L2: 本号专属 Box 兜底补测（优先 roster 掩码定向召回，次选历史相似召回）
    if available_units is not None and len(usable) < min_owned_needed:
        existing_keys = {tuple(sorted(r.attacks)) for r in recs}
        masked_added = await _recall_and_verify_with_roster(
            defend_norm,
            available_units,
            existing_keys,
            candidate_count=96,
            sim_limit=10,
            repeat_count=3,
            min_win_rate=0.5,
        )
        added = 0
        for er in masked_added:
            key = tuple(sorted(er.attacks))
            if key not in existing_keys:
                existing_keys.add(key)
                usable.append(er)
                added += 1

        if len(usable) < min_owned_needed:
            expanded = await jjc_server.pick_attack_suggestions(
                list(defend_norm),
                pick_per_levels=(16, 4, 3, 2, 2),
                include_hot_team=True,
                suggestion_limit=60,
            )
            box_candidates = [
                cand
                for cand in expanded
                if len(cand) == 5
                and all(uid in available_units for uid in cand)
                and tuple(sorted(cand)) not in existing_keys
            ][:10]
            if box_candidates:
                extra_recs = await jjc_server.simulate_battle_batch_single_enemy(
                    box_candidates,
                    list(defend_norm),
                    to_max_unit_attr=True,
                    repeat_count=3,
                    use_cache=True,
                )
                for er in extra_recs:
                    er.results = [x for x in er.results if x.result != eJJCStatus.UNKNOWN]
                    if er.results and er.win_rate >= 0.5:
                        usable.append(er)
                        added += 1

        if added:
            note += f"，专属Box补测新增 {added} 队"

    ranked = _dedup_and_rank(usable, recommendation_rank_key)

    # L3: 可选高置信度复验（对 Top 3 追加 5 轮模拟）
    if extra_verify and ranked:
        top_slice = ranked[:3]
        verified: List[Any] = []
        for rec in top_slice:
            vrec = await jjc_server.simulate_battle_multiple(
                list(rec.attacks),
                list(defend_norm),
                to_max_unit_attr=True,
                repeat_count=5,
                use_cache=False,
            )
            if vrec and vrec.results:
                verified.append(vrec)
            else:
                verified.append(rec)
        ranked = sorted(verified + ranked[3:], key=recommendation_rank_key)
        note += "，已对Top3高置信复验"

    return ranked, note


def _find_bottleneck_units(
    slot_recs: Dict[int, List[Any]],
    slots: Sequence[int],
) -> Set[int]:
    """识别在多队候选中高频锁死（占比 >=80%）的冲突瓶颈角色（如水星、水电）。"""
    slot_freq: Counter = Counter()
    total_presence: Counter = Counter()
    for s in slots:
        recs = slot_recs.get(s) or []
        if not recs:
            continue
        sample = recs[:32]
        cnt: Counter = Counter()
        for r in sample:
            for u in set(r.attacks):
                cnt[u] += 1
        threshold = max(1, int(len(sample) * 0.8))
        for u, c in cnt.items():
            total_presence[u] += c
            if c >= threshold:
                slot_freq[u] += 1

    bottlenecks = {u for u, sc in slot_freq.items() if sc >= 2}
    if bottlenecks:
        return bottlenecks
    return {u for u, _ in total_presence.most_common(2)}


async def _resolve_pjjc_conflict_with_recall(
    defend_slots: Sequence[Optional[List[int]]],
    active_slots: Sequence[int],
    slot_recs: Dict[int, List[Any]],
    base_roster: Set[int],
    *,
    max_recall_rounds: int = 2,
) -> Tuple[List[List[Any]], List[str]]:
    """
    Tier 2 冲突感知排除角色补召回：
      - 3 队场景：优先锚定最优 2 队无冲突配对，从 base_roster 剔除已占 10 人后为第 3 队定向补召回；
        若连任意 2 队都无法无冲突配对，则屏蔽跨队瓶颈角色（如水星/水电）解开死结后重组合。
      - 2 队场景：锚定其一最优解，排除已占 5 人后为另一队补召回。
    """
    (
        _jjc_server,
        _JJCRecord,
        _eJJCStatus,
        _combine,
        recommendation_rank_key,
        _group_key,
    ) = _get_jjc_engine()

    notes: List[str] = []
    if len(active_slots) < 2 or len(base_roster) < len(active_slots) * 5:
        return [], notes

    rounds_used = 0
    best_groups: List[List[Any]] = []

    def _try_combine() -> List[List[Any]]:
        return _combine_non_overlapping([slot_recs.get(s, []) for s in active_slots])

    def _merge_slot(slot_idx: int, new_recs: Sequence[Any]) -> int:
        if not new_recs:
            return 0
        before = {tuple(sorted(r.attacks)) for r in slot_recs.get(slot_idx, [])}
        merged = _dedup_and_rank(
            list(slot_recs.get(slot_idx, [])) + list(new_recs),
            recommendation_rank_key,
        )
        slot_recs[slot_idx] = merged
        after = {tuple(sorted(r.attacks)) for r in merged}
        return len(after - before)

    # 策略 A：3 队场景，尝试锚定 2 队无冲突配对 -> 排除已占 10 人补召回第 3 队
    if len(active_slots) == 3:
        anchors: List[Tuple[Tuple[float, float, float], int, List[Any]]] = []
        for missing in active_slots:
            pair = [s for s in active_slots if s != missing]
            pair_groups = _combine_non_overlapping(
                [slot_recs.get(pair[0], []), slot_recs.get(pair[1], [])],
                max_results=8,
            )
            if pair_groups:
                anchors.append((_group_rank_key(pair_groups[0]), missing, pair_groups[0]))
        anchors.sort(key=lambda item: item[0])

        for _pair_key, missing, anchor_pair in anchors:
            if rounds_used >= max_recall_rounds:
                break
            defend_m = defend_slots[missing]
            if not defend_m:
                continue
            used_10 = {uid for rec in anchor_pair for uid in rec.attacks}
            allowed = base_roster - used_10
            existing_keys = {tuple(sorted(r.attacks)) for r in slot_recs.get(missing, [])}
            rounds_used += 1
            new_recs = await _recall_and_verify_with_roster(
                [_norm_unit_id(int(u)) for u in defend_m if int(u) > 100],
                allowed,
                existing_keys,
                candidate_count=96,
                sim_limit=10,
                repeat_count=5,
                min_win_rate=0.6,
            )
            added = _merge_slot(missing, new_recs)
            notes.append(f"避让补召回队{missing + 1}新增{added}队")
            groups = _try_combine()
            if groups:
                best_groups = groups
                if min(r.win_rate for r in groups[0]) >= 0.8:
                    return best_groups, notes

    # 策略 B：2 队场景（锚定一队排除 5 人补另一队），或 3 队全卡死时屏蔽瓶颈角色解结
    if not best_groups and rounds_used < max_recall_rounds:
        if len(active_slots) == 2:
            s0, s1 = active_slots[0], active_slots[1]
            # 先尝试保留非空且胜率更高的一队，给另一队补召回
            directions: List[Tuple[int, int]] = []
            if slot_recs.get(s0):
                directions.append((s0, s1))
            if slot_recs.get(s1):
                directions.append((s1, s0))
            directions.sort(
                key=lambda pair: _group_rank_key([slot_recs[pair[0]][0]])
            )
            for keep_s, target_s in directions:
                if rounds_used >= max_recall_rounds:
                    break
                defend_t = defend_slots[target_s]
                if not defend_t or not slot_recs.get(keep_s):
                    continue
                used_5 = set(slot_recs[keep_s][0].attacks)
                allowed = base_roster - used_5
                existing_keys = {tuple(sorted(r.attacks)) for r in slot_recs.get(target_s, [])}
                rounds_used += 1
                new_recs = await _recall_and_verify_with_roster(
                    [_norm_unit_id(int(u)) for u in defend_t if int(u) > 100],
                    allowed,
                    existing_keys,
                    candidate_count=96,
                    sim_limit=10,
                    repeat_count=5,
                    min_win_rate=0.6,
                )
                added = _merge_slot(target_s, new_recs)
                notes.append(f"避让补召回队{target_s + 1}新增{added}队")
                groups = _try_combine()
                if groups:
                    best_groups = groups
                    if min(r.win_rate for r in groups[0]) >= 0.8:
                        return best_groups, notes
        else:
            bottlenecks = _find_bottleneck_units(slot_recs, active_slots)
            if bottlenecks:
                allowed = base_roster - bottlenecks
                b_names = "、".join(db.get_unit_name(u) for u in sorted(bottlenecks))
                for target_s in active_slots:
                    if rounds_used >= max_recall_rounds:
                        break
                    defend_t = defend_slots[target_s]
                    if not defend_t:
                        continue
                    existing_keys = {tuple(sorted(r.attacks)) for r in slot_recs.get(target_s, [])}
                    rounds_used += 1
                    new_recs = await _recall_and_verify_with_roster(
                        [_norm_unit_id(int(u)) for u in defend_t if int(u) > 100],
                        allowed,
                        existing_keys,
                        candidate_count=96,
                        sim_limit=10,
                        repeat_count=5,
                        min_win_rate=0.6,
                    )
                    added = _merge_slot(target_s, new_recs)
                    notes.append(f"去瓶颈({b_names})补队{target_s + 1}新增{added}队")
                    groups = _try_combine()
                    if groups:
                        best_groups = groups
                        if min(r.win_rate for r in groups[0]) >= 0.8:
                            return best_groups, notes

    return best_groups, notes


def _build_safe_pjjc_decks(
    client: pcrclient,
    solved_by_slot: Dict[int, List[int]],
    slot_labels: Dict[int, str],
    drop_slots: Set[int],
) -> Tuple[List[DeckListData], List[Tuple[int, List[int], str]]]:
    """
    构造满足 PCR 协议零跨队重复约束的 PJJC 3 队 DeckListData。
    对于被弃队或隐藏队槽位：原队若 5 人完整且与已选队零冲突则原样保留，否则保留不冲突成员并从高练度剩余角色补位至 5 人。
    """
    used_units: Set[int] = set()
    final_by_slot: Dict[int, Tuple[List[int], str]] = {}

    for slot_i in sorted(solved_by_slot):
        units = db.deck_sort_unit(list(solved_by_slot[slot_i]))
        used_units.update(units)
        final_by_slot[slot_i] = (units, slot_labels.get(slot_i, "求解"))

    # 预先准备账号剩余角色按练度排序的候选池（高品级 -> 高星 -> 高等级）
    owned_ranked = [
        uid
        for uid, _u in sorted(
            client.data.unit.items(),
            key=lambda kv: (
                int(kv[1].promotion_level),
                int(kv[1].unit_rarity),
                int(kv[1].unit_level),
                -int(kv[0]),
            ),
            reverse=True,
        )
    ]

    for slot_i in range(3):
        if slot_i in final_by_slot:
            continue
        party_type = getattr(ePartyType, f"GRAND_ARENA_{slot_i + 1}")
        old = client.data.deck_list.get(party_type)
        old_ids: List[int] = []
        if old:
            for k in range(1, 6):
                uid = int(getattr(old, f"unit_id_{k}", 0) or 0)
                if uid and uid in client.data.unit and uid not in old_ids:
                    old_ids.append(uid)

        is_dropped = slot_i in drop_slots
        if len(old_ids) == 5 and not (set(old_ids) & used_units):
            units = db.deck_sort_unit(old_ids)
            used_units.update(units)
            tag = "弃队-保留原队" if is_dropped else "隐藏队-保留原队"
            final_by_slot[slot_i] = (units, tag)
        else:
            kept = [u for u in old_ids if u not in used_units]
            fillers: List[int] = []
            for cand in owned_ranked:
                if len(kept) + len(fillers) >= 5:
                    break
                if cand not in used_units and cand not in kept:
                    fillers.append(cand)
            combined = db.deck_sort_unit(kept + fillers)
            used_units.update(combined)
            tag = "弃队占位" if is_dropped else "隐藏队防重占位"
            final_by_slot[slot_i] = (combined, tag)

    deck_list: List[DeckListData] = []
    summary_rows: List[Tuple[int, List[int], str]] = []
    for slot_i in range(3):
        units, tag = final_by_slot[slot_i]
        party_type = getattr(ePartyType, f"GRAND_ARENA_{slot_i + 1}")
        deck = DeckListData()
        deck.deck_number = party_type
        deck.unit_list = list(units)
        deck_list.append(deck)
        summary_rows.append((slot_i, units, tag))

    deck_list.sort(key=lambda x: x.deck_number)
    return deck_list, summary_rows


_STAR_UNIT_RE = re.compile(r"^([3-6])星?(.+)$")
_SLOT_LABEL_RE = re.compile(
    r"^(?:第\s*([1-3])\s*队|(?:进攻|防守|攻|防|队|队伍|pjjc|team|t|p|d)\s*([1-3])|([1-3]))$",
    re.IGNORECASE,
)


def _resolve_unit_token(token: str) -> Optional[Tuple[int, Optional[int]]]:
    """解析单个角色 token（支持角色昵称、星级前缀如 3水电/3星水电、以及 4/6 位角色 ID）。"""
    tok = token.strip()
    if not tok:
        return None

    uid = get_id_from_name(tok)
    if uid:
        return (int(uid) * 100 + 1, None)

    if tok.isdigit():
        num = int(tok)
        if 1000 <= num < 10000 or 100000 < num < 1000000:
            norm = _norm_unit_id(num)
            if norm in getattr(db, "unit_data", {}):
                return (norm, None)
        return None

    m = _STAR_UNIT_RE.match(tok)
    if m:
        star = int(m.group(1))
        rest = m.group(2).strip()
        uid = get_id_from_name(rest)
        if uid:
            return (int(uid) * 100 + 1, star)

    return None


def _extract_slot_index(label: str) -> Optional[int]:
    cleaned = label.strip().rstrip(":：)）、.。")
    m = _SLOT_LABEL_RE.match(cleaned)
    if not m:
        return None
    for grp in m.groups():
        if grp:
            return int(grp) - 1
    return None


def _parse_manual_arena_teams(
    text: str,
    *,
    max_teams: int,
) -> List[Tuple[int, str, List[int], List[Optional[int]]]]:
    """
    解析手动竞技场编队文本（兼容一键编队写法：队名 角色x5 或纯 角色x5，支持星级前缀与槽位编号）。
    返回 [(slot_index, label, unit_ids, star_overrides), ...]，其中 slot_index 为 0-based。
    """
    raw = (text or "").strip()
    if not raw:
        raise AbortError("未提供队伍阵容文本")

    raw_lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if len(raw_lines) == 1 and max_teams > 1:
        for sep in ("|", "；", ";"):
            if sep in raw_lines[0]:
                parts = [p.strip() for p in raw_lines[0].split(sep) if p.strip()]
                if 1 <= len(parts) <= max_teams:
                    raw_lines = parts
                    break

    if not raw_lines:
        raise AbortError("未提供有效的队伍阵容")
    if len(raw_lines) > max_teams:
        raise AbortError(f"最多支持 {max_teams} 支队伍，当前提供了 {len(raw_lines)} 行")

    parsed_rows: List[Tuple[Optional[int], str, List[int], List[Optional[int]]]] = []
    unknown_units: List[str] = []

    for line_no, line in enumerate(raw_lines, 1):
        tokens = line.split()
        if not tokens:
            continue

        label: Optional[str] = None
        explicit_slot: Optional[int] = None

        first_resolved = _resolve_unit_token(tokens[0])
        if first_resolved is None:
            label = tokens[0].rstrip(":：")
            tokens = tokens[1:]
            if max_teams > 1:
                explicit_slot = _extract_slot_index(label)
            if not tokens:
                raise AbortError(f"第 {line_no} 行【{label}】未提供任何角色")

        units: List[int] = []
        stars: List[Optional[int]] = []
        for tok in tokens:
            res = _resolve_unit_token(tok)
            if res is None:
                unknown_units.append(tok)
                continue
            uid, star = res
            units.append(uid)
            stars.append(star)

        if unknown_units:
            continue

        if not (1 <= len(units) <= 5):
            raise AbortError(f"第 {line_no} 行队伍人数须为 1-5 人，当前为 {len(units)} 人")
        if len(set(units)) != len(units):
            dup_names = [db.get_unit_name(u) for u, c in Counter(units).items() if c > 1]
            raise AbortError(f"第 {line_no} 行队伍内存在重复角色：{'、'.join(dup_names)}")

        parsed_rows.append((explicit_slot, label or f"第{line_no}队", units, stars))

    if unknown_units:
        raise AbortError(f"未知昵称：{', '.join(dict.fromkeys(unknown_units))}")
    if not parsed_rows:
        raise AbortError("未能解析出任何有效队伍")

    if max_teams == 1:
        _slot, label, units, stars = parsed_rows[0]
        return [(0, label, units, stars)]

    explicit_slots = [row[0] for row in parsed_rows]
    if all(s is not None for s in explicit_slots):
        if len(set(explicit_slots)) != len(explicit_slots):
            raise AbortError("队伍槽位编号重复，请检查第 1/2/3 队标签")
        return [(int(slot), label, units, stars) for slot, label, units, stars in parsed_rows]

    if any(s is not None for s in explicit_slots):
        raise AbortError("槽位编号混用：请全部使用明确编号（如 队1/队2/队3）或全部按顺序书写")

    return [(idx, label, units, stars) for idx, (_slot, label, units, stars) in enumerate(parsed_rows)]


class _ArenaBackBase(Module):
    def target_rank(self) -> int:
        raise NotImplementedError

    def selected_team_index(self) -> int:
        raise NotImplementedError

    def only_owned(self) -> bool:
        raise NotImplementedError

    def auto_set_deck(self) -> bool:
        raise NotImplementedError

    def auto_star5(self) -> bool:
        raise NotImplementedError

    def extra_verify(self) -> bool:
        raise NotImplementedError

    def get_rank_from_user_info(self, user_info: ProfileUserInfo) -> int:
        raise NotImplementedError

    async def self_rank(self, client: pcrclient) -> int:
        raise NotImplementedError

    async def get_rank_info(self, client: pcrclient, rank: int):
        raise NotImplementedError

    async def get_opponent_info(self, client: pcrclient, viewer_id: int):
        raise NotImplementedError

    async def get_arena_history(self, client: pcrclient):
        raise NotImplementedError

    async def get_history_detail(self, log_id: int, client: pcrclient):
        raise NotImplementedError

    def _audit_and_fix_units(
        self,
        unit_ids: Sequence[int],
        client: pcrclient,
        *,
        star_overrides: Optional[Dict[int, Optional[int]]] = None,
        allow_star_change: Optional[bool] = None,
    ) -> List[ChangeRarityUnit]:
        """战前练度自检：显式调星或 5★降星恢复 + 品级加成/6★/专武1预警。"""
        star_fixes: List[ChangeRarityUnit] = []
        under_rank: List[str] = []
        missing_r6: List[str] = []
        missing_ue1: List[str] = []
        star_enabled = self.auto_star5() if allow_star_change is None else allow_star_change

        max_rank = db.equip_max_rank
        seen: Set[int] = set()
        for uid in unit_ids:
            if uid in seen:
                continue
            seen.add(uid)
            u = client.data.unit.get(uid)
            if not u:
                continue
            uname = db.get_unit_name(uid)
            target_star = star_overrides.get(uid) if star_overrides else None
            if star_enabled:
                now_star = u.battle_rarity if u.battle_rarity else u.unit_rarity
                if target_star is not None:
                    if u.unit_rarity == 5 and 3 <= target_star <= 5 and target_star != now_star:
                        star_fixes.append(ChangeRarityUnit(unit_id=uid, battle_rarity=target_star))
                    elif target_star != now_star:
                        self._warn(f"星级无法调整：{uname}({now_star}★ -> {target_star}★)")
                elif u.unit_rarity == 5 and u.battle_rarity != 0:
                    star_fixes.append(ChangeRarityUnit(unit_id=uid, battle_rarity=5))

            if int(u.promotion_level) < max_rank - 1:
                under_rank.append(f"{uname}(R{int(u.promotion_level)})")
            if 6 in getattr(db, "unit_rarity", {}).get(uid, {}) and u.unit_rarity < 6:
                missing_r6.append(uname)
            ue_slots = u.unique_equip_slot or []
            if uid in getattr(db, "unit_unique_equip", {}) and (not ue_slots or not ue_slots[0].is_slot):
                missing_ue1.append(uname)

        if under_rank:
            self._warn(f"无品级加成预警：{'、'.join(under_rank)}")
        if missing_r6:
            self._warn(f"未升6★预警：{'、'.join(missing_r6)}")
        if missing_ue1:
            self._warn(f"未开专武1预警：{'、'.join(missing_ue1)}")
        return star_fixes

    def target_mode(self) -> str:
        return "auto"

    def arena_type(self) -> str:
        raise NotImplementedError

    @staticmethod
    def _rank_reach_hint(self_rank: int, cur_rank: int) -> str:
        if cur_rank <= 0 or self_rank <= 0:
            return "名次未知"
        if cur_rank == self_rank:
            return "同排名"
        if cur_rank > self_rank:
            return f"对方已在你下方(+{cur_rank - self_rank}名)"
        diff = self_rank - cur_rank
        max_typical = max(15, int(self_rank * 0.25))
        if diff > max_typical:
            return f"领先{diff}名，可能超出当前可刷范围"
        return f"领先{diff}名，可挑战区间"

    async def _sync_history_to_intel(self, client: pcrclient) -> Tuple[int, List[BattleRecord]]:
        acct_key = resolve_account_key(client, getattr(self, "_parent", None))
        try:
            if self.arena_type() == "jjc":
                return await intel_store.sync_jjc_history(client, acct_key)
            return await intel_store.sync_pjjc_history(client, acct_key)
        except Exception as exc:
            self._warn(f"情报库增量同步失败（不影响回刺）：{exc}")
            return 0, []

    async def _log_recent_history_summary(self, client: pcrclient, self_rank: int) -> None:
        inserted, records = await self._sync_history_to_intel(client)
        if not records:
            raise AbortError("暂无对战记录")
        head_records = records[:10]
        self._log(
            f"近期{self.arena_type().upper()}攻防战报（当前第 {self_rank} 名 | 本次同步新增 {inserted} 条，展示最新 {len(head_records)} 条）："
        )
        rank_cache: Dict[int, int] = {}
        for idx, rec in enumerate(head_records, 1):
            ts_str = datetime.fromtimestamp(rec.versus_time).strftime("%m-%d %H:%M") if rec.versus_time else "未知时间"
            mode_tag = "主动进攻" if rec.is_challenge else "被刺防守"
            if rec.my_win is True:
                res_tag = "胜" if rec.is_challenge else "守住"
            elif rec.my_win is False:
                res_tag = "负" if rec.is_challenge else "被破"
            else:
                res_tag = "未知"
            cur_rank = rank_cache.get(rec.opp_viewer_id)
            if cur_rank is None and rec.opp_viewer_id:
                try:
                    uinfo = (await client.get_profile(rec.opp_viewer_id)).user_info
                    cur_rank = self.get_rank_from_user_info(uinfo)
                except Exception:
                    cur_rank = 0
                rank_cache[rec.opp_viewer_id] = cur_rank
            rank_str = (
                f"现第{cur_rank}名/{self._rank_reach_hint(self_rank, cur_rank)}"
                if cur_rank
                else "现排名未知"
            )
            self._log(
                f"{idx:02}. [{ts_str}] [{mode_tag}-{res_tag}] {rec.opp_name}({rec.opp_viewer_id}) | {rank_str}"
            )

    @staticmethod
    def _history_item_is_challenge(h: Any) -> Optional[bool]:
        val = getattr(h, "is_challenge", None)
        if val is None:
            return None
        return bool(val)

    @staticmethod
    def _history_item_my_win(h: Any, h_detail: Any = None) -> Optional[bool]:
        round_res = getattr(h_detail, "win_or_lose", None) if h_detail is not None else None
        if not isinstance(round_res, list):
            round_res = None
        wol = getattr(h_detail, "win_or_lose", None) if (h_detail is not None and not isinstance(getattr(h_detail, "win_or_lose", None), list)) else getattr(h, "win_or_lose", None)
        return is_my_win(
            wol,
            getattr(h, "win_number", None),
            getattr(h, "lose_number", None),
            round_res,
        )

    async def _resolve_target_defend(self, client: pcrclient):
        target_mode: str = self.target_mode()
        target_rank: int = self.target_rank()
        self_rank = await self.self_rank(client)

        if target_mode == "history":
            await self._log_recent_history_summary(client, self_rank)
            return None

        if target_rank > 0 and target_mode != "defense":
            target = await self.get_rank_info(client, target_rank)
            target_info = (await client.get_profile(target.viewer_id)).user_info
            reach_hint = self._rank_reach_hint(self_rank, target_rank)
            self._log(f"目标：{target_info.user_name}({target.viewer_id})")
            self._log(f"排名：{self_rank} -> {target_rank}({target_info.user_name}) [{reach_hint}]")
            defend = await self.get_defend_from_info(target)
            # 顺手同步历史沉淀情报（不阻塞主流程）
            await self._sync_history_to_intel(client)
            return defend

        # 记录类查询顺手同步情报库
        await self._sync_history_to_intel(client)
        historys = await self.get_arena_history(client)
        if not historys:
            raise AbortError("没有对战记录")

        history = None
        history_detail = None

        if target_mode == "defense":
            nth = max(1, abs(target_rank)) if target_rank != 0 else 1
            def_losses: List[Tuple[int, Any, Any]] = []
            def_all: List[Tuple[int, Any, Any]] = []
            for i, h in enumerate(historys):
                list_is_chal = self._history_item_is_challenge(h)
                if list_is_chal is True:
                    continue
                if list_is_chal is False:
                    # PJJC 列表自带 is_challenge 与胜负场数，可跳过无关 detail RPC
                    list_win = self._history_item_my_win(h, None)
                    def_all.append((i, h, None))
                    if list_win is False:
                        def_losses.append((i, h, None))
                        if len(def_losses) >= nth:
                            break
                else:
                    h_detail = await self.get_history_detail(h.log_id, client)
                    if not h_detail.is_challenge:
                        my_w = self._history_item_my_win(h, h_detail)
                        def_all.append((i, h, h_detail))
                        if my_w is False:
                            def_losses.append((i, h, h_detail))
                            if len(def_losses) >= nth:
                                break

            if len(def_losses) >= nth:
                orig_idx, history, history_detail = def_losses[nth - 1]
                self._log(f"查找第{orig_idx + 1}条记录（最近第{nth}条被刺防守失败）")
            elif len(def_all) >= nth:
                orig_idx, history, history_detail = def_all[nth - 1]
                self._log(
                    f"未找到第{nth}条防守失败记录，回退至第{orig_idx + 1}条记录（最近第{nth}条被刺防守-已守住）"
                )
            elif def_all:
                raise AbortError(f"最近对战记录中仅找到 {len(def_all)} 条被刺防守记录，不足第 {nth} 条")
            else:
                raise AbortError("最近对战记录中没有被刺防守记录")

            if history_detail is None:
                history_detail = await self.get_history_detail(history.log_id, client)
        else:
            rec_idx = -target_rank
            if rec_idx == 0:
                for i, h in enumerate(historys):
                    list_is_chal = self._history_item_is_challenge(h)
                    if list_is_chal is False:
                        continue
                    h_detail = await self.get_history_detail(h.log_id, client)
                    if h_detail.is_challenge:
                        self._log(f"查找第{i + 1}条记录（最近主动挑战）")
                        history = h
                        history_detail = h_detail
                        break
                if history is None or history_detail is None:
                    raise AbortError("对战记录中没有主动挑战记录")
            else:
                self._log(f"查找第{rec_idx}条对战记录")
                if len(historys) < rec_idx:
                    raise AbortError(f"只有{len(historys)}条对战记录")
                history = historys[rec_idx - 1]
                history_detail = await self.get_history_detail(history.log_id, client)

        opp_user = history.opponent_user
        target_info = (await client.get_profile(opp_user.viewer_id)).user_info
        cur_rank = self.get_rank_from_user_info(target_info)
        my_w = self._history_item_my_win(history, history_detail)
        time_str = datetime.fromtimestamp(history.versus_time).strftime("%Y-%m-%d %H:%M:%S")
        if history_detail.is_challenge:
            mode_tag = "主动进攻-胜" if my_w is True else ("主动进攻-负" if my_w is False else "主动进攻")
        else:
            mode_tag = "被刺防守-已守住" if my_w is True else ("被刺防守-被破" if my_w is False else "被刺防守")
        reach_hint = self._rank_reach_hint(self_rank, cur_rank)
        self._log(f"对手：{opp_user.user_name}({opp_user.viewer_id}) | {time_str} [{mode_tag}]")
        self._log(f"排名：{self_rank} -> {cur_rank}({target_info.user_name}) [{reach_hint}]")

        if history_detail.is_challenge:
            defend = await self.get_defend_from_history_detail(history_detail)
        else:
            try:
                target = await self.get_opponent_info(client, opp_user.viewer_id)
                defend = await self.get_defend_from_info(target)
            except AbortError as exc:
                raise AbortError(
                    f"目标对手 {opp_user.user_name}({opp_user.viewer_id}) 当前第 {cur_rank} 名"
                    f"（战报 {time_str} [{mode_tag}]）：{exc}"
                ) from exc

        return defend

    async def get_defend_from_info(self, info):
        raise NotImplementedError

    async def get_defend_from_history_detail(self, history_detail):
        raise NotImplementedError


@description(
    "基于本机 MZQ 实时模拟的 JJC 回刺查询与自动配队。\n"
    "对手排名：0=最近一条主动挑战记录；<0=对战记录第|n|条（-1最新）；>0=排行榜第n名。\n"
    "指令额外支持：防守/被刺 [第N条]（精准定位被刺防守失败对手）、战报（只读查看近期攻防摘要）。"
)
@name("jjc回刺查询")
@default(True)
@singlechoice("jjc_back_target_mode", "目标筛选模式", "auto", ["auto", "defense", "history"])
@booltype("jjc_back_extra_verify", "Top3高置信加赛(5轮)", False)
@booltype("jjc_back_auto_star5", "自动恢复5★", True)
@booltype("jjc_back_auto_set_deck", "自动设置进攻队", True)
@booltype("jjc_back_only_owned", "仅用本号已拥有角色", True)
@inttype("opponent_jjc_attack_team_id", "选用第几套方案", 1, list(range(1, 10)))
@inttype("opponent_jjc_rank", "对手排名(<=0查记录)", -1, list(range(-20, 101)))
class jjc_back(_ArenaBackBase):
    def arena_type(self) -> str:
        return "jjc"

    def target_mode(self) -> str:
        return str(self.get_config("jjc_back_target_mode") or "auto")

    def target_rank(self) -> int:
        return int(self.get_config("opponent_jjc_rank"))

    def selected_team_index(self) -> int:
        return int(self.get_config("opponent_jjc_attack_team_id")) - 1

    def only_owned(self) -> bool:
        return bool(self.get_config("jjc_back_only_owned"))

    def auto_set_deck(self) -> bool:
        return bool(self.get_config("jjc_back_auto_set_deck"))

    def auto_star5(self) -> bool:
        return bool(self.get_config("jjc_back_auto_star5"))

    def extra_verify(self) -> bool:
        return bool(self.get_config("jjc_back_extra_verify"))

    async def self_rank(self, client: pcrclient) -> int:
        return (await client.get_arena_info()).arena_info.rank

    def get_rank_from_user_info(self, user_info: ProfileUserInfo) -> int:
        return user_info.arena_rank

    async def get_rank_info(self, client: pcrclient, rank: int) -> RankingSearchOpponent:
        for page in range(1, 6):
            ranking = {info.rank: info for info in (await client.arena_rank(20, page)).ranking}
            if rank in ranking:
                return ranking[rank]
        raise AbortError("对手不在前100名，无法从排行榜查询")

    async def get_opponent_info(self, client: pcrclient, viewer_id: int) -> RankingSearchOpponent:
        for page in range(1, 6):
            ranking = {info.viewer_id: info for info in (await client.arena_rank(20, page)).ranking}
            if viewer_id in ranking:
                return ranking[viewer_id]
        raise AbortError("对手不在前100名，无法获取当前防守阵容")

    async def get_arena_history(self, client: pcrclient) -> List[VersusResult]:
        return (await client.get_arena_history()).versus_result_list

    async def get_history_detail(self, log_id: int, client: pcrclient) -> VersusResultDetail:
        return (await client.get_arena_history_detail(log_id)).versus_result_detail

    async def get_defend_from_info(self, info: RankingSearchOpponent) -> List[int]:
        return [unit.id for unit in info.arena_deck][-5:]

    async def get_defend_from_history_detail(self, history_detail: VersusResultDetail) -> List[int]:
        return [unit.id for unit in history_detail.vs_user_arena_deck][-5:]

    async def do_task(self, client: pcrclient):
        available_units = (
            {uid for uid, u in client.data.unit.items() if int(u.promotion_level) >= 7}
            if self.only_owned()
            else None
        )
        defend = await self._resolve_target_defend(client)
        if defend is None:
            return
        defend_str = f"防守方：【{_format_unit_names(defend)}】"

        ranked, note = await _solve_single_defense(
            defend,
            available_units=available_units,
            min_owned_needed=4,
            extra_verify=self.extra_verify(),
        )
        if not ranked:
            raise AbortError(f"{defend_str}\n未找到本号可用的高胜率解（{note}）")

        pick_idx = self.selected_team_index()
        if self.auto_set_deck():
            if 0 <= pick_idx < len(ranked):
                chosen = ranked[pick_idx]
                star_fixes = self._audit_and_fix_units(chosen.attacks, client)
                if star_fixes:
                    names = "|".join(db.get_unit_name(x.unit_id) for x in star_fixes)
                    self._log(f"自动恢复 5★：{names}")
                    await client.unit_change_rarity(star_fixes)
                sorted_ids = db.deck_sort_unit(list(chosen.attacks))
                await client.deck_update(ePartyType.ARENA, sorted_ids)
                self._log(
                    f"来源：求解 | 已自动写入 JJC 进攻队（方案 #{pick_idx + 1}，胜率 {chosen.win_rate * 100:.1f}%）："
                    f"{_format_unit_names(sorted_ids)}"
                )
            else:
                self._warn(f"可用方案仅 {len(ranked)} 套，无法选用第 {pick_idx + 1} 套")

        top_n = max(8, pick_idx + 1)
        lines = [defend_str, f"求解概况：{note}", "-------"]
        lines.extend(_format_record_line(i + 1, rec) for i, rec in enumerate(ranked[:top_n]))
        self._log("\n".join(lines))


@description(
    "基于本机 MZQ 实时模拟的 PJJC 三层渐进无冲突回刺查询与自动配队：\n"
    "1) 全量缓存无冲突组合；2) 冲突避让 Roster 掩码补召回（优先 3-0 真解）；3) 仍无 3 队解时自动降级为三局两胜弃一队。\n"
    "对手排名：0=最近一条主动挑战记录；<0=对战记录第|n|条（-1最新）；>0=排行榜第n名。\n"
    "指令额外支持：防守/被刺 [第N条]（精准定位被刺防守失败对手）、战报（只读查看近期攻防摘要）。"
)
@name("pjjc回刺查询")
@default(True)
@singlechoice("pjjc_back_target_mode", "目标筛选模式", "auto", ["auto", "defense", "history"])
@booltype("pjjc_back_allow_drop_one", "3队无解时自动降级弃一队", True)
@booltype("pjjc_back_conflict_recall", "冲突时排除角色补召回(优先3-0)", True)
@inttype("pjjc_back_drop_slot", "强制弃队(0自动/1-3指定弃队)", 0, [0, 1, 2, 3])
@booltype("pjjc_back_extra_verify", "首选方案高置信加赛(5轮)", False)
@booltype("pjjc_back_auto_star5", "自动恢复5★", True)
@booltype("pjjc_back_auto_set_deck", "自动设置3队进攻", True)
@booltype("pjjc_back_only_owned", "仅用本号已拥有角色", True)
@inttype("opponent_pjjc_attack_team_id", "选用第几套3队方案", 1, list(range(1, 10)))
@inttype("opponent_pjjc_rank", "对手排名(<=0查记录)", -1, list(range(-20, 101)))
class pjjc_back(_ArenaBackBase):
    def arena_type(self) -> str:
        return "pjjc"

    def target_mode(self) -> str:
        return str(self.get_config("pjjc_back_target_mode") or "auto")

    def target_rank(self) -> int:
        return int(self.get_config("opponent_pjjc_rank"))

    def selected_team_index(self) -> int:
        return int(self.get_config("opponent_pjjc_attack_team_id")) - 1

    def only_owned(self) -> bool:
        return bool(self.get_config("pjjc_back_only_owned"))

    def auto_set_deck(self) -> bool:
        return bool(self.get_config("pjjc_back_auto_set_deck"))

    def auto_star5(self) -> bool:
        return bool(self.get_config("pjjc_back_auto_star5"))

    def extra_verify(self) -> bool:
        return bool(self.get_config("pjjc_back_extra_verify"))

    def force_drop_slot(self) -> Optional[int]:
        val = int(self.get_config("pjjc_back_drop_slot"))
        return (val - 1) if val in (1, 2, 3) else None

    def conflict_recall_enabled(self) -> bool:
        return bool(self.get_config("pjjc_back_conflict_recall"))

    def allow_drop_one(self) -> bool:
        return bool(self.get_config("pjjc_back_allow_drop_one"))

    async def self_rank(self, client: pcrclient) -> int:
        return (await client.get_grand_arena_info()).grand_arena_info.rank

    def get_rank_from_user_info(self, user_info: ProfileUserInfo) -> int:
        return user_info.grand_arena_rank

    async def get_rank_info(self, client: pcrclient, rank: int) -> GrandArenaSearchOpponent:
        for page in range(1, 6):
            ranking = {info.rank: info for info in (await client.grand_arena_rank(20, page)).ranking}
            if rank in ranking:
                return ranking[rank]
        raise AbortError("对手不在前100名，无法从排行榜查询")

    async def get_opponent_info(self, client: pcrclient, viewer_id: int) -> GrandArenaSearchOpponent:
        for page in range(1, 6):
            ranking = {info.viewer_id: info for info in (await client.grand_arena_rank(20, page)).ranking}
            if viewer_id in ranking:
                return ranking[viewer_id]
        return GrandArenaSearchOpponent(viewer_id=viewer_id)

    async def get_arena_history(self, client: pcrclient) -> List[GrandArenaHistoryInfo]:
        return (await client.get_grand_arena_history()).grand_arena_history_list

    async def get_history_detail(self, log_id: int, client: pcrclient) -> GrandArenaHistoryDetailInfo:
        return (await client.get_grand_arena_history_detail(log_id)).grand_arena_history_detail

    async def get_defend_from_info(self, info: GrandArenaSearchOpponent) -> List[Optional[List[int]]]:
        slots: List[Optional[List[int]]] = [None, None, None]
        if info.grand_arena_deck:
            for idx, attr in enumerate(("first", "second", "third")):
                team = getattr(info.grand_arena_deck, attr, None)
                if team and team[0].id != 2:
                    slots[idx] = [u.id for u in team][-5:]

        visible_cnt = sum(1 for s in slots if s is not None)
        if visible_cnt < 3:
            cached = self.find_cache(str(info.viewer_id))
            if isinstance(cached, list) and len(cached) >= visible_cnt and any(cached):
                if len(cached) == 3 and all(x is None or isinstance(x, list) for x in cached):
                    merged = [slots[i] if slots[i] is not None else cached[i] for i in range(3)]
                    slots = merged
                    self._log("已从本地缓存补全对手 PJJC 隐藏防守阵容")
                elif all(isinstance(x, list) for x in cached):
                    for i in range(min(3, len(cached))):
                        if slots[i] is None:
                            slots[i] = cached[i]
                    self._log("已从本地缓存补全对手 PJJC 隐藏防守阵容")

        if sum(1 for s in slots if s is not None) < 3 and getattr(info, "viewer_id", None):
            intel_slots, _ = intel_store.get_opponent_latest_defenses(
                "pjjc", viewer_id=int(info.viewer_id), days=14
            )
            filled_any = False
            for i in range(3):
                if slots[i] is None and intel_slots[i]:
                    slots[i] = intel_slots[i]
                    filled_any = True
            if filled_any:
                self._log("已从历史情报库补全对手 PJJC 隐藏防守阵容")

        if not any(slots):
            raise AbortError("对手防守全部隐藏且无本地缓存/历史情报，请先通过主动交战记录或 #pjjc盲攻 探路")
        return slots

    async def get_defend_from_history_detail(self, history_detail: GrandArenaHistoryDetailInfo) -> List[Optional[List[int]]]:
        slots: List[Optional[List[int]]] = [None, None, None]
        deck = history_detail.vs_user_grand_arena_deck
        for idx, attr in enumerate(("first", "second", "third")):
            team = getattr(deck, attr, None)
            if team and team[0].id != 2:
                slots[idx] = [u.id for u in team][-5:]
        if sum(1 for s in slots if s is not None) >= 2:
            self.save_cache(str(history_detail.vs_user_viewer_id), slots)
        return slots

    async def do_task(self, client: pcrclient):
        jjc_server = _get_jjc_engine()[0]

        available_units = (
            {uid for uid, u in client.data.unit.items() if int(u.promotion_level) >= 7}
            if self.only_owned()
            else None
        )
        defend_slots = await self._resolve_target_defend(client)
        if defend_slots is None:
            return

        defend_lines = ["防守方："]
        visible_indices: List[int] = []
        for idx, team in enumerate(defend_slots):
            if team:
                visible_indices.append(idx)
                defend_lines.append(f"  第{idx + 1}队：{_format_unit_names(team)}")
            else:
                defend_lines.append(f"  第{idx + 1}队：[隐藏/未知]")
        defend_str = "\n".join(defend_lines)

        forced_drop = self.force_drop_slot()
        if forced_drop is not None and forced_drop in visible_indices:
            target_slots = [s for s in visible_indices if s != forced_drop]
            if not target_slots:
                raise AbortError(f"{defend_str}\n强制弃第{forced_drop + 1}队后已无其他可见防守队")
        else:
            target_slots = list(visible_indices)
            forced_drop = None

        # 逐支待求解防守队拉取单解（不再因单队无解直接中断整局）
        slot_recs: Dict[int, List[Any]] = {}
        notes: List[str] = []
        for idx in target_slots:
            recs, note = await _solve_single_defense(
                defend_slots[idx],
                available_units=available_units,
                min_owned_needed=6,
                extra_verify=False,
            )
            slot_recs[idx] = recs
            notes.append(f"队{idx + 1}:{note}")

        if not any(slot_recs.values()):
            raise AbortError(f"{defend_str}\n所有可见防守队均未找到可用解（{' | '.join(notes)}）")

        # 准备冲突避让补召回时的基础角色池
        def _resolve_base_roster() -> Set[int]:
            if available_units is not None:
                return set(available_units)
            with jjc_server._model_inference_lock:
                if jjc_server.model_manager.load_if_available() and jjc_server.model_manager.vocabulary:
                    return set(jjc_server.model_manager.vocabulary.unit_ids)
            return set()

        solved_slots: List[int] = list(target_slots)
        dropped_slot: Optional[int] = forced_drop
        source_mode = (
            f"弃一队(手动弃第{forced_drop + 1}队)"
            if forced_drop is not None
            else (f"{len(target_slots)}队求解")
        )
        drop_compare_note = ""

        # Tier 1: 全量缓存快速零冲突组合
        groups = _combine_non_overlapping([slot_recs.get(s, []) for s in solved_slots])

        # Tier 2: 冲突感知 Roster 掩码补召回（把冲突解成 3-0 真解，或手动弃一队后解开剩余 2 队冲突）
        if not groups and len(solved_slots) >= 2 and self.conflict_recall_enabled():
            base_roster = _resolve_base_roster()
            if base_roster:
                groups, recall_notes = await _resolve_pjjc_conflict_with_recall(
                    defend_slots,
                    solved_slots,
                    slot_recs,
                    base_roster,
                    max_recall_rounds=2,
                )
                notes.extend(recall_notes)
                if groups:
                    source_mode = (
                        f"弃一队(手动弃第{forced_drop + 1}队+冲突避让补解)"
                        if forced_drop is not None
                        else f"冲突避让{len(solved_slots)}队补解"
                    )

        # Tier 3: 三局两胜「弃一队」自动降级兜底（仅在 3 队目标且允许降级时触发）
        if not groups and forced_drop is None and len(target_slots) == 3 and self.allow_drop_one():
            drop_candidates: List[Tuple[Tuple[float, float, float], int, List[int], List[List[Any]]]] = []
            compare_parts: List[str] = []
            for cand_drop in target_slots:
                pair = [s for s in target_slots if s != cand_drop]
                pair_groups = _combine_non_overlapping([slot_recs.get(pair[0], []), slot_recs.get(pair[1], [])])
                if pair_groups:
                    rank = _group_rank_key(pair_groups[0])
                    drop_candidates.append((rank, cand_drop, pair, pair_groups))
                    avg_pct = (-rank[0]) * 100.0
                    compare_parts.append(f"弃第{cand_drop + 1}队:{avg_pct:.1f}%({len(pair_groups)}套)")
                else:
                    compare_parts.append(f"弃第{cand_drop + 1}队:无无冲突解")

            if drop_candidates:
                drop_candidates.sort(key=lambda item: item[0])
                _best_rank, best_drop, best_pair, best_pair_groups = drop_candidates[0]
                dropped_slot = best_drop
                solved_slots = best_pair
                groups = best_pair_groups
                reason = "单队无可用解" if not slot_recs.get(best_drop) else "3队角色冲突"
                source_mode = f"弃一队(自动弃第{best_drop + 1}队-{reason})"
                drop_compare_note = "弃队评估：" + " / ".join(compare_parts)
                notes.append(f"降级弃第{best_drop + 1}队")

        if not groups:
            raise AbortError(
                f"{defend_str}\n求解概况：{' | '.join(notes)}\n"
                "各队单解存在严重角色冲突，无法组成零重复的 PJJC 进攻方案"
            )

        # 可选对首选方案的各队追加高置信度复验
        pick_idx = self.selected_team_index()
        if self.extra_verify() and 0 <= pick_idx < len(groups):
            verified_group: List[Any] = []
            for pos, rec in enumerate(groups[pick_idx]):
                def_team = defend_slots[solved_slots[pos]]
                vrec = await jjc_server.simulate_battle_multiple(
                    list(rec.attacks),
                    list(def_team),
                    to_max_unit_attr=True,
                    repeat_count=5,
                    use_cache=False,
                )
                verified_group.append(vrec if (vrec and vrec.results) else rec)
            groups[pick_idx] = verified_group
            notes.append(f"方案#{pick_idx + 1}已高置信复验")

        # 写入进攻队（构造满足 15 人零重复协议约束的完整 3 队）
        written_summary: List[Tuple[int, List[int], str]] = []
        if self.auto_set_deck():
            if 0 <= pick_idx < len(groups):
                chosen_group = groups[pick_idx]
                all_atk_ids = [uid for rec in chosen_group for uid in rec.attacks]
                star_fixes = self._audit_and_fix_units(all_atk_ids, client)
                if star_fixes:
                    names = "|".join(db.get_unit_name(x.unit_id) for x in star_fixes)
                    self._log(f"自动恢复 5★：{names}")
                    await client.unit_change_rarity(star_fixes)

                solved_by_slot: Dict[int, List[int]] = {}
                slot_labels: Dict[int, str] = {}
                for pos, slot_i in enumerate(solved_slots):
                    rec = chosen_group[pos]
                    solved_by_slot[slot_i] = list(rec.attacks)
                    slot_labels[slot_i] = f"求解 {rec.win_rate * 100:.1f}%"

                drop_set = {dropped_slot} if dropped_slot is not None else set()
                deck_list, written_summary = _build_safe_pjjc_decks(
                    client,
                    solved_by_slot,
                    slot_labels,
                    drop_set,
                )
                await client.deck_update_list(deck_list)
                self._log(f"来源：{source_mode} | 已自动写入 PJJC 进攻队（方案 #{pick_idx + 1}）")
                for slot_i, units, tag in written_summary:
                    self._log(f"  写入第{slot_i + 1}队 [{tag}]：{_format_unit_names(units)}")
            else:
                self._warn(f"无冲突组合仅 {len(groups)} 套，无法选用第 {pick_idx + 1} 套")
        else:
            self._log(f"来源：{source_mode} | 仅查询模式（未写入游戏进攻队）")

        top_n = max(4, pick_idx + 1)
        out_lines = [defend_str, f"求解概况：{' | '.join(notes)}"]
        if drop_compare_note:
            out_lines.append(drop_compare_note)
        out_lines.append("=======")
        for g_idx, grp in enumerate(groups[:top_n], 1):
            avg_wr = sum(r.win_rate for r in grp) / len(grp) * 100.0
            drop_tag = f" | 弃第{dropped_slot + 1}队" if dropped_slot is not None else ""
            out_lines.append(f"【方案 #{g_idx} | 平均胜率 {avg_wr:.1f}%{drop_tag}】")
            by_slot = {solved_slots[pos]: grp[pos] for pos in range(len(solved_slots))}
            for slot_i in range(3):
                if slot_i in by_slot:
                    rec = by_slot[slot_i]
                    out_lines.append(
                        f"  对第{slot_i + 1}队: [{rec.win_rate * 100:5.1f}%] "
                        f"{rec.description(include_attack=True, include_defend=False)}"
                    )
                elif dropped_slot == slot_i:
                    out_lines.append(f"  对第{slot_i + 1}队: [已弃队]")
                else:
                    out_lines.append(f"  对第{slot_i + 1}队: [隐藏防守-未求解]")
        self._log("\n".join(out_lines))


def _format_limit_end_time(raw_end_time: Any) -> str:
    if raw_end_time is None:
        return "未知时间"
    if isinstance(raw_end_time, (int, float)):
        return db.format_time(datetime.fromtimestamp(raw_end_time))
    return db.format_time(db.parse_time(raw_end_time))


def _check_defend_limit(module: Module, limit_info: Any) -> None:
    """统一校验 JJC/PJJC 官方换防次数上限并输出剩余额度日志。"""
    if not limit_info:
        return
    if limit_info.round_max_limited_times and limit_info.round_times >= limit_info.round_max_limited_times:
        ok_time = _format_limit_end_time(limit_info.round_end_time)
        raise AbortError(f"已达到本轮换防次数上限({limit_info.round_max_limited_times})，请于 {ok_time} 后再试")
    if limit_info.daily_max_limited_times and limit_info.daily_times >= limit_info.daily_max_limited_times:
        raise AbortError(f"已达到今日换防次数上限({limit_info.daily_max_limited_times})，请于明日再试")
    msg = f"（{_format_limit_end_time(limit_info.round_end_time)}刷新）" if limit_info.round_times else ""
    module._log(
        f"本轮换防次数：{limit_info.round_times}/{limit_info.round_max_limited_times}{msg}\n"
        f"今日换防次数：{limit_info.daily_times}/{limit_info.daily_max_limited_times}"
    )


class _SingleManualDeckBase(_ArenaBackBase):
    def party_type(self) -> ePartyType:
        raise NotImplementedError

    def side_label(self) -> str:
        raise NotImplementedError

    def team_text(self) -> str:
        raise NotImplementedError

    async def pre_write_check(self, client: pcrclient) -> None:
        pass

    async def do_task(self, client: pcrclient):
        parsed = _parse_manual_arena_teams(self.team_text(), max_teams=1)
        _slot, label, units, stars = parsed[0]

        missing = [db.get_unit_name(u) for u in units if u not in client.data.unit]
        if missing:
            raise AbortError(f"未持有角色：{'、'.join(missing)}")
        if len(units) < 5:
            self._warn(f"{label}仅包含 {len(units)} 名角色（不足 5 人）")

        await self.pre_write_check(client)

        star_overrides = {u: s for u, s in zip(units, stars)}
        star_fixes = self._audit_and_fix_units(
            units,
            client,
            star_overrides=star_overrides,
            allow_star_change=self.auto_star5(),
        )
        if star_fixes:
            desc = "|".join(f"{db.get_unit_name(x.unit_id)}->{x.battle_rarity}★" for x in star_fixes)
            self._log(f"自动调星：{desc}")
            await client.unit_change_rarity(star_fixes)

        sorted_ids = db.deck_sort_unit(units)
        await client.deck_update(self.party_type(), sorted_ids)
        self._log(f"来源：手动指定 | 已写入 JJC {self.side_label()}（{label}）：{_format_unit_names(sorted_ids)}")


class _PjjcManualDeckBase(_ArenaBackBase):
    def slot_party_type(self, slot_i: int) -> ePartyType:
        raise NotImplementedError

    def side_label(self) -> str:
        raise NotImplementedError

    def teams_text(self) -> str:
        raise NotImplementedError

    async def pre_write_check(self, client: pcrclient) -> None:
        pass

    async def do_task(self, client: pcrclient):
        parsed = _parse_manual_arena_teams(self.teams_text(), max_teams=3)

        specified_by_slot: Dict[int, Tuple[str, List[int], List[Optional[int]]]] = {}
        missing_all: List[str] = []
        for slot_i, label, units, stars in parsed:
            for u in units:
                if u not in client.data.unit:
                    missing_all.append(f"{label}:{db.get_unit_name(u)}")
            if len(units) < 5:
                self._warn(f"第{slot_i + 1}队({label})仅包含 {len(units)} 名角色（不足 5 人）")
            specified_by_slot[slot_i] = (label, units, stars)

        if missing_all:
            raise AbortError(f"未持有角色：{'、'.join(missing_all)}")

        # 合并指定槽位与保留槽位，并强制做 3 队零重复校验
        final_slots: Dict[int, Tuple[List[int], str]] = {}
        for slot_i in range(3):
            if slot_i in specified_by_slot:
                label, units, _stars = specified_by_slot[slot_i]
                final_slots[slot_i] = (db.deck_sort_unit(units), f"手动:{label}")
            else:
                party_type = self.slot_party_type(slot_i)
                old = client.data.deck_list.get(party_type)
                old_ids: List[int] = []
                if old:
                    for k in range(1, 6):
                        uid = int(getattr(old, f"unit_id_{k}", 0) or 0)
                        if uid and uid in client.data.unit and uid not in old_ids:
                            old_ids.append(uid)
                if not old_ids:
                    raise AbortError(
                        f"第{slot_i + 1}队未指定且原{self.side_label()}为空，请完整提供第{slot_i + 1}队阵容"
                    )
                final_slots[slot_i] = (db.deck_sort_unit(old_ids), "保留原队")

        for a, b in itertools.combinations(range(3), 2):
            overlap = set(final_slots[a][0]) & set(final_slots[b][0])
            if overlap:
                names = "、".join(db.get_unit_name(u) for u in sorted(overlap))
                if a in specified_by_slot and b in specified_by_slot:
                    raise AbortError(f"第{a + 1}队与第{b + 1}队存在重复角色：{names}")
                kept_slot = b if a in specified_by_slot else a
                spec_slot = a if a in specified_by_slot else b
                raise AbortError(
                    f"第{spec_slot + 1}队与保留的原第{kept_slot + 1}队存在重复角色：{names}，"
                    f"请同时指定第{kept_slot + 1}队或完整传入 3 队"
                )

        # 在消费任何换防次数或调星前先完成限次预检
        await self.pre_write_check(client)

        all_spec_units: List[int] = []
        star_overrides: Dict[int, Optional[int]] = {}
        for slot_i in sorted(specified_by_slot):
            _label, units, stars = specified_by_slot[slot_i]
            all_spec_units.extend(units)
            for u, s in zip(units, stars):
                star_overrides[u] = s

        star_fixes = self._audit_and_fix_units(
            all_spec_units,
            client,
            star_overrides=star_overrides,
            allow_star_change=self.auto_star5(),
        )
        if star_fixes:
            desc = "|".join(f"{db.get_unit_name(x.unit_id)}->{x.battle_rarity}★" for x in star_fixes)
            self._log(f"自动调星：{desc}")
            await client.unit_change_rarity(star_fixes)

        deck_list: List[DeckListData] = []
        for slot_i in range(3):
            party_type = self.slot_party_type(slot_i)
            deck = DeckListData()
            deck.deck_number = party_type
            deck.unit_list = list(final_slots[slot_i][0])
            deck_list.append(deck)
        deck_list.sort(key=lambda x: x.deck_number)
        await client.deck_update_list(deck_list)

        self._log(
            f"来源：手动指定 | 已写入 PJJC {self.side_label()}（更新第 {','.join(str(s + 1) for s in sorted(specified_by_slot))} 队）"
        )
        for slot_i in range(3):
            units, tag = final_slots[slot_i]
            self._log(f"  写入第{slot_i + 1}队 [{tag}]：{_format_unit_names(units)}")


@description(
    "手动直接写入 JJC 进攻队（不走求解器），格式对齐一键编队：\n"
    "如：进攻1 紫罗兰 火机 水多娜 sls els（支持 3水电 星级前缀，可省略队名）"
)
@name("jjc进攻队")
@default(True)
@booltype("jjc_atk_auto_star5", "自动调星/恢复5★", True)
@texttype("jjc_atk_team_text", "进攻阵容(1-5名角色)", "")
class jjc_set_atk(_SingleManualDeckBase):
    def party_type(self) -> ePartyType:
        return ePartyType.ARENA

    def side_label(self) -> str:
        return "进攻队"

    def team_text(self) -> str:
        return str(self.get_config("jjc_atk_team_text") or "")

    def auto_star5(self) -> bool:
        return bool(self.get_config("jjc_atk_auto_star5"))


@description(
    "手动直接写入 JJC 防守队（自动检查官方换防次数上限），格式对齐一键编队：\n"
    "如：防守1 跳跳虎 蜘蛛 水多娜 sls 蚊子（支持 3水电 星级前缀，可省略队名）"
)
@name("jjc防守队")
@default(True)
@booltype("jjc_def_auto_star5", "自动调星/恢复5★", True)
@texttype("jjc_def_team_text", "防守阵容(1-5名角色)", "")
class jjc_set_def(_SingleManualDeckBase):
    def party_type(self) -> ePartyType:
        return ePartyType.ARENA_DEF

    def side_label(self) -> str:
        return "防守队"

    def team_text(self) -> str:
        return str(self.get_config("jjc_def_team_text") or "")

    def auto_star5(self) -> bool:
        return bool(self.get_config("jjc_def_auto_star5"))

    async def pre_write_check(self, client: pcrclient) -> None:
        info = await client.get_arena_info()
        _check_defend_limit(self, getattr(info, "update_deck_times_limit", None))


@description(
    "手动直接写入 PJJC 进攻队（不走求解器），格式对齐一键编队，一行一队（支持 1-3 队）：\n"
    "如：\n进攻1 紫罗兰 火机 水多娜 sls els\n进攻2 水星 水电 妹弓 白猫 黑猫\n进攻3 春剑 黄骑 蜘蛛 梦狐 雪女\n"
    "若行首使用 队1/队2/队3（或 1/2/3）可只覆盖指定槽位并保留其余队伍。"
)
@name("pjjc进攻队")
@default(True)
@booltype("pjjc_atk_auto_star5", "自动调星/恢复5★", True)
@texttype("pjjc_atk_teams_text", "进攻阵容(一行一队)", "")
class pjjc_set_atk(_PjjcManualDeckBase):
    def slot_party_type(self, slot_i: int) -> ePartyType:
        return getattr(ePartyType, f"GRAND_ARENA_{slot_i + 1}")

    def side_label(self) -> str:
        return "进攻队"

    def teams_text(self) -> str:
        return str(self.get_config("pjjc_atk_teams_text") or "")

    def auto_star5(self) -> bool:
        return bool(self.get_config("pjjc_atk_auto_star5"))


@description(
    "手动直接写入 PJJC 防守队（自动检查官方换防次数上限），格式对齐一键编队，一行一队（支持 1-3 队）：\n"
    "如：\n防守1 跳跳虎 蜘蛛 水多娜 sls 蚊子\n防守2 布丁 黄骑 水星 修驴 梦狐\n防守3 若菜 妹弓 水emt 魔驴 雪女\n"
    "若行首使用 防守1/队1/1 等槽位编号，可只覆盖指定槽位并保留其余防守队。"
)
@name("pjjc防守队")
@default(True)
@booltype("pjjc_def_auto_star5", "自动调星/恢复5★", True)
@texttype("pjjc_def_teams_text", "防守阵容(一行一队)", "")
class pjjc_set_def(_PjjcManualDeckBase):
    def slot_party_type(self, slot_i: int) -> ePartyType:
        return getattr(ePartyType, f"GRAND_ARENA_DEF_{slot_i + 1}")

    def side_label(self) -> str:
        return "防守队"

    def teams_text(self) -> str:
        return str(self.get_config("pjjc_def_teams_text") or "")

    def auto_star5(self) -> bool:
        return bool(self.get_config("pjjc_def_auto_star5"))

    async def pre_write_check(self, client: pcrclient) -> None:
        info = await client.get_grand_arena_info()
        _check_defend_limit(self, getattr(info, "update_deck_times_limit", None))


class _ArenaInfoBase(Module):
    @property
    def use_cache(self) -> bool:
        raise NotImplementedError

    def arena_type(self) -> str:
        raise NotImplementedError

    def extract_visible_defenses(self, info: Any) -> List[Optional[List[int]]]:
        return []

    async def get_rank_info(self, client: pcrclient, num: int, page: int):
        raise NotImplementedError

    async def get_user_name(self, client: pcrclient, viewer_id: int) -> str:
        cached = self.find_cache(str(viewer_id))
        if cached is None or not self.use_cache:
            uname = (await client.get_profile(viewer_id)).user_info.user_name
            self.save_cache(str(viewer_id), uname)
            return uname
        return cached

    async def do_task(self, client: pcrclient):
        self._log(f"时间：{db.format_time(apiclient.datetime)}")
        snapshot_entries: List[Tuple[int, int, str, List[Optional[List[int]]]]] = []
        for page in range(1, 4):
            ranking = await self.get_rank_info(client, 20, page)
            for info in ranking:
                if info.rank > 51:
                    break
                uname = await self.get_user_name(client, info.viewer_id)
                you = " <--- 你" if info.viewer_id == client.data.uid else ""
                fav = db.get_unit_name(info.favorite_unit.id) if getattr(info, "favorite_unit", None) else "?"
                self._log(f"{info.rank:02}: ({info.viewer_id}){uname}-{fav}{you}")
                slots = self.extract_visible_defenses(info)
                if any(slots):
                    snapshot_entries.append((int(info.rank), int(info.viewer_id), str(uname), slots))
        if snapshot_entries:
            try:
                intel_store.record_rank_defenses(self.arena_type(), snapshot_entries)
            except Exception:
                pass


@booltype("jjc_info_cache", "使用本地缓存昵称(防高频)", True)
@description("透视 JJC 前 51 名玩家昵称与看板角色")
@name("jjc透视")
@default(True)
class jjc_info(_ArenaInfoBase):
    @property
    def use_cache(self) -> bool:
        return bool(self.get_config("jjc_info_cache"))

    def arena_type(self) -> str:
        return "jjc"

    def extract_visible_defenses(self, info: RankingSearchOpponent) -> List[Optional[List[int]]]:
        team = extract_jjc_deck(getattr(info, "arena_deck", None))
        return [team] if len(team) == 5 else []

    async def get_rank_info(self, client: pcrclient, num: int, page: int) -> List[RankingSearchOpponent]:
        return (await client.arena_rank(num, page)).ranking


@booltype("pjjc_info_cache", "使用本地缓存昵称(防高频)", True)
@description("透视 PJJC 前 51 名玩家昵称与看板角色")
@name("pjjc透视")
@default(True)
class pjjc_info(_ArenaInfoBase):
    @property
    def use_cache(self) -> bool:
        return bool(self.get_config("pjjc_info_cache"))

    def arena_type(self) -> str:
        return "pjjc"

    def extract_visible_defenses(self, info: GrandArenaSearchOpponent) -> List[Optional[List[int]]]:
        return extract_pjjc_deck_slots(getattr(info, "grand_arena_deck", None))

    async def get_rank_info(self, client: pcrclient, num: int, page: int) -> List[GrandArenaSearchOpponent]:
        return (await client.grand_arena_rank(num, page)).ranking


class _ShuffleTeamBase(Module):
    def team_cnt(self) -> int:
        return 3

    def deck_num(self, num: int) -> ePartyType:
        raise NotImplementedError

    async def check_limit(self, client: pcrclient):
        pass

    def shuffle_candidate(self) -> List[List[int]]:
        n = self.team_cnt()
        return [list(x) for x in itertools.permutations(range(n)) if all(x[i] != i for i in range(n))]

    async def do_task(self, client: pcrclient):
        ids = random.choice(self.shuffle_candidate())
        deck_list: List[DeckListData] = []
        for i in range(self.team_cnt()):
            src_num = self.deck_num(i)
            units = client.data.deck_list.get(src_num)
            if not units:
                raise AbortError(f"第{i + 1}队尚未配置阵容，无法错排")
            units_id = [getattr(units, f"unit_id_{k}") for k in range(1, 6)]
            deck = DeckListData()
            deck.deck_number = self.deck_num(ids[i])
            deck.unit_list = units_id
            deck_list.append(deck)

        await self.check_limit(client)
        deck_list.sort(key=lambda x: x.deck_number)
        self._log("错排映射：\n" + "\n".join(f"第{i + 1}队 -> 第{j + 1}队" for i, j in enumerate(ids)))
        await client.deck_update_list(deck_list)


@description("将 PJJC 进攻 3 队随机错排（3 队全部换位）")
@name("pjjc换攻")
class pjjc_atk_shuffle_team(_ShuffleTeamBase):
    def deck_num(self, num: int) -> ePartyType:
        return getattr(ePartyType, f"GRAND_ARENA_{num + 1}")


@description("将 PJJC 防守 3 队随机错排（自动检查官方换防次数上限）")
@name("pjjc换防")
class pjjc_def_shuffle_team(_ShuffleTeamBase):
    def deck_num(self, num: int) -> ePartyType:
        return getattr(ePartyType, f"GRAND_ARENA_DEF_{num + 1}")

    async def check_limit(self, client: pcrclient):
        info = await client.get_grand_arena_info()
        _check_defend_limit(self, getattr(info, "update_deck_times_limit", None))
