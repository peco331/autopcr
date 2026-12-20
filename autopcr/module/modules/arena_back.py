"""
竞技场增强工具套件（基于本机 jjc_server + mzq-server 实时胜率模拟）。

包含 6 个单次工具模块（均不自动发起战斗/结算，仅查询榜单/历史、实时模拟解阵与更新编队）：
  - jjc_back: JJC 回刺查询（Box 过滤 + 专属补测 + MZQ 实时胜率 + 自动写进攻队）
  - pjjc_back: PJJC 回刺查询（3 队全局无冲突最优胜率组合 + 对手缓存 + 自动写 3 队进攻）
  - pjjc_def_shuffle_team: PJJC 防守阵容随机错排（带官方换防次数上限检查）
  - pjjc_atk_shuffle_team: PJJC 进攻阵容随机错排
  - jjc_info: JJC 前 51 名透视（默认开启本地缓存）
  - pjjc_info: PJJC 前 51 名透视（默认开启本地缓存）
"""

from __future__ import annotations

import asyncio
from datetime import datetime
import itertools
import os
import random
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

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
from ..config import booltype, inttype
from ..modulebase import Module, default, description, name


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


async def _solve_single_defense(
    defend: Sequence[int],
    available_units: Optional[Set[int]],
    min_owned_needed: int = 4,
    extra_verify: bool = False,
) -> Tuple[List[Any], str]:
    """
    三层求解单支防守队：
      1) jjc_server.get_attack_recommendations(defend)（SQLite 缓存 + ONNX + MZQ 模拟）
      2) 按本账号可用 Box 过滤；若可用解不足 min_owned_needed，扩大 ONNX 召回仅筛本号拥有阵容送 MZQ 补测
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

    # L2: 本号专属 Box 兜底补测
    if available_units is not None and len(usable) < min_owned_needed:
        existing_keys = {tuple(sorted(r.attacks)) for r in recs}
        expanded = jjc_server.pick_attack_suggestions(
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
        ][:12]
        if box_candidates:
            extra_recs = await jjc_server.simulate_battle_batch_single_enemy(
                box_candidates,
                list(defend_norm),
                to_max_unit_attr=True,
                repeat_count=3,
                use_cache=True,
            )
            added = 0
            for er in extra_recs:
                er.results = [x for x in er.results if x.result != eJJCStatus.UNKNOWN]
                if er.results and er.win_rate >= 0.5:
                    usable.append(er)
                    added += 1
            note += f"，专属Box补测新增 {added} 队"

    # 去重并按胜率与击杀速度排序
    dedup: Dict[Tuple[int, ...], Any] = {}
    for r in usable:
        key = tuple(sorted(r.attacks))
        if key not in dedup or recommendation_rank_key(r) < recommendation_rank_key(dedup[key]):
            dedup[key] = r
    ranked = sorted(dedup.values(), key=recommendation_rank_key)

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

    def _audit_and_fix_units(self, unit_ids: Sequence[int], client: pcrclient) -> List[ChangeRarityUnit]:
        """战前练度自检：5★降星恢复 + 品级加成/6★/专武1预警。"""
        star_fixes: List[ChangeRarityUnit] = []
        under_rank: List[str] = []
        missing_r6: List[str] = []
        missing_ue1: List[str] = []

        max_rank = db.equip_max_rank
        for uid in unit_ids:
            u = client.data.unit.get(uid)
            if not u:
                continue
            uname = db.get_unit_name(uid)
            if self.auto_star5() and u.unit_rarity == 5 and u.battle_rarity != 0:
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

    async def _resolve_target_defend(self, client: pcrclient):
        target_rank: int = self.target_rank()
        self_rank = await self.self_rank(client)

        if target_rank > 0:
            target = await self.get_rank_info(client, target_rank)
            target_info = (await client.get_profile(target.viewer_id)).user_info
            self._log(f"目标：{target_info.user_name}({target.viewer_id})")
            self._log(f"排名：{self_rank} -> {target_rank}({target_info.user_name})")
            defend = await self.get_defend_from_info(target)
        else:
            historys = await self.get_arena_history(client)
            if not historys:
                raise AbortError("没有对战记录")
            rec_idx = -target_rank
            if rec_idx == 0:
                history = None
                history_detail = None
                for i, h in enumerate(historys):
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
            mode_tag = "主动进攻" if history_detail.is_challenge else "被刺防守"
            self._log(
                f"对手：{opp_user.user_name}({opp_user.viewer_id}) | "
                f"{datetime.fromtimestamp(history.versus_time).strftime('%Y-%m-%d %H:%M:%S')} [{mode_tag}]"
            )
            self._log(f"排名：{self_rank} -> {cur_rank}({target_info.user_name})")

            if history_detail.is_challenge:
                defend = await self.get_defend_from_history_detail(history_detail)
            else:
                target = await self.get_opponent_info(client, opp_user.viewer_id)
                defend = await self.get_defend_from_info(target)

        return defend

    async def get_defend_from_info(self, info):
        raise NotImplementedError

    async def get_defend_from_history_detail(self, history_detail):
        raise NotImplementedError


@description(
    "基于本机 MZQ 实时模拟的 JJC 回刺查询与自动配队。\n"
    "对手排名：0=最近一条主动挑战记录；<0=对战记录第|n|条（-1最新）；>0=排行榜第n名。"
)
@name("jjc回刺查询")
@default(True)
@booltype("jjc_back_extra_verify", "Top3高置信加赛(5轮)", False)
@booltype("jjc_back_auto_star5", "自动恢复5★", True)
@booltype("jjc_back_auto_set_deck", "自动设置进攻队", True)
@booltype("jjc_back_only_owned", "仅用本号已拥有角色", True)
@inttype("opponent_jjc_attack_team_id", "选用第几套方案", 1, list(range(1, 10)))
@inttype("opponent_jjc_rank", "对手排名(<=0查记录)", -1, list(range(-20, 101)))
class jjc_back(_ArenaBackBase):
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
                self._log(f"已自动写入 JJC 进攻队（方案 #{pick_idx + 1}，胜率 {chosen.win_rate * 100:.1f}%）：{_format_unit_names(sorted_ids)}")
            else:
                self._warn(f"可用方案仅 {len(ranked)} 套，无法选用第 {pick_idx + 1} 套")

        top_n = max(8, pick_idx + 1)
        lines = [defend_str, f"求解概况：{note}", "-------"]
        lines.extend(_format_record_line(i + 1, rec) for i, rec in enumerate(ranked[:top_n]))
        self._log("\n".join(lines))


@description(
    "基于本机 MZQ 实时模拟的 PJJC 3 队无冲突回刺查询与自动配队。\n"
    "对手排名：0=最近一条主动挑战记录；<0=对战记录第|n|条（-1最新）；>0=排行榜第n名。"
)
@name("pjjc回刺查询")
@default(True)
@booltype("pjjc_back_extra_verify", "首选方案高置信加赛(5轮)", False)
@booltype("pjjc_back_auto_star5", "自动恢复5★", True)
@booltype("pjjc_back_auto_set_deck", "自动设置3队进攻", True)
@booltype("pjjc_back_only_owned", "仅用本号已拥有角色", True)
@inttype("opponent_pjjc_attack_team_id", "选用第几套3队方案", 1, list(range(1, 10)))
@inttype("opponent_pjjc_rank", "对手排名(<=0查记录)", -1, list(range(-20, 101)))
class pjjc_back(_ArenaBackBase):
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
                # 兼容旧缓存（List[List[int]]）或 3 槽缓存
                if len(cached) == 3 and all(x is None or isinstance(x, list) for x in cached):
                    merged = [slots[i] if slots[i] is not None else cached[i] for i in range(3)]
                    slots = merged
                    self._log("已从本地缓存补全对手 PJJC 隐藏防守阵容")
                elif all(isinstance(x, list) for x in cached):
                    for i in range(min(3, len(cached))):
                        if slots[i] is None:
                            slots[i] = cached[i]
                    self._log("已从本地缓存补全对手 PJJC 隐藏防守阵容")

        if not any(slots):
            raise AbortError("对手防守全部隐藏且无本地缓存，请先通过交战记录查询或试探进攻一次")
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
        (
            jjc_server,
            _JJCRecord,
            _eJJCStatus,
            combine_pjjc_attack,
            _rec_key,
            recommendation_group_rank_key,
        ) = _get_jjc_engine()

        available_units = (
            {uid for uid, u in client.data.unit.items() if int(u.promotion_level) >= 7}
            if self.only_owned()
            else None
        )
        defend_slots = await self._resolve_target_defend(client)

        defend_lines = ["防守方："]
        visible_indices: List[int] = []
        for idx, team in enumerate(defend_slots):
            if team:
                visible_indices.append(idx)
                defend_lines.append(f"  第{idx + 1}队：{_format_unit_names(team)}")
            else:
                defend_lines.append(f"  第{idx + 1}队：[隐藏/未知]")
        defend_str = "\n".join(defend_lines)

        # 逐支可见防守队求解（串行控制 NAS mzq-server 内存峰值稳定）
        per_team_recs: List[List[Any]] = []
        notes: List[str] = []
        for idx in visible_indices:
            recs, note = await _solve_single_defense(
                defend_slots[idx],
                available_units=available_units,
                min_owned_needed=6,
                extra_verify=False,
            )
            if not recs:
                raise AbortError(f"{defend_str}\n第{idx + 1}队未找到本号可用的高胜率解（{note}）")
            per_team_recs.append(recs[:12])
            notes.append(f"队{idx + 1}:{note}")

        # 全局无角色冲突组合求解
        groups = combine_pjjc_attack(per_team_recs, defend=False)
        if not groups:
            raise AbortError(f"{defend_str}\n各队单解存在角色冲突，无法组成零重复的 PJJC 进攻方案")
        groups.sort(key=recommendation_group_rank_key)

        # 可选对首选方案的各队追加高置信度复验
        pick_idx = self.selected_team_index()
        if self.extra_verify() and 0 <= pick_idx < len(groups):
            verified_group: List[Any] = []
            for pos, rec in enumerate(groups[pick_idx]):
                def_team = defend_slots[visible_indices[pos]]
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

        # 写入进攻队（仅覆写可见防守对应的队位；若 3 队全可见则一次写完 3 队）
        if self.auto_set_deck():
            if 0 <= pick_idx < len(groups):
                chosen_group = groups[pick_idx]
                all_atk_ids = [uid for rec in chosen_group for uid in rec.attacks]
                star_fixes = self._audit_and_fix_units(all_atk_ids, client)
                if star_fixes:
                    names = "|".join(db.get_unit_name(x.unit_id) for x in star_fixes)
                    self._log(f"自动恢复 5★：{names}")
                    await client.unit_change_rarity(star_fixes)

                deck_list: List[DeckListData] = []
                # 保留隐藏队原有进攻队，不清空未求解队位
                chosen_by_slot = {visible_indices[pos]: chosen_group[pos] for pos in range(len(visible_indices))}
                for slot_i in range(3):
                    party_type = getattr(ePartyType, f"GRAND_ARENA_{slot_i + 1}")
                    deck = DeckListData()
                    deck.deck_number = party_type
                    if slot_i in chosen_by_slot:
                        deck.unit_list = db.deck_sort_unit(list(chosen_by_slot[slot_i].attacks))
                    else:
                        old = client.data.deck_list.get(party_type)
                        if old:
                            deck.unit_list = [getattr(old, f"unit_id_{k}") for k in range(1, 6)]
                        else:
                            continue
                    deck_list.append(deck)
                if deck_list:
                    await client.deck_update_list(deck_list)
                    self._log(f"已自动写入 PJJC 进攻队（方案 #{pick_idx + 1}，覆盖第 {','.join(str(i + 1) for i in visible_indices)} 队）")
            else:
                self._warn(f"无冲突组合仅 {len(groups)} 套，无法选用第 {pick_idx + 1} 套")

        top_n = max(4, pick_idx + 1)
        out_lines = [defend_str, f"求解概况：{' | '.join(notes)}", "======="]
        for g_idx, grp in enumerate(groups[:top_n], 1):
            avg_wr = sum(r.win_rate for r in grp) / len(grp) * 100.0
            out_lines.append(f"【方案 #{g_idx} | 平均胜率 {avg_wr:.1f}%】")
            for pos, rec in enumerate(grp):
                slot_no = visible_indices[pos] + 1
                out_lines.append(f"  对第{slot_no}队: [{rec.win_rate * 100:5.1f}%] {rec.description(include_attack=True, include_defend=False)}")
        self._log("\n".join(out_lines))


class _ArenaInfoBase(Module):
    @property
    def use_cache(self) -> bool:
        raise NotImplementedError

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
        for page in range(1, 4):
            ranking = await self.get_rank_info(client, 20, page)
            for info in ranking:
                if info.rank > 51:
                    break
                uname = await self.get_user_name(client, info.viewer_id)
                you = " <--- 你" if info.viewer_id == client.data.uid else ""
                fav = db.get_unit_name(info.favorite_unit.id) if getattr(info, "favorite_unit", None) else "?"
                self._log(f"{info.rank:02}: ({info.viewer_id}){uname}-{fav}{you}")


@booltype("jjc_info_cache", "使用本地缓存昵称(防高频)", True)
@description("透视 JJC 前 51 名玩家昵称与看板角色")
@name("jjc透视")
@default(True)
class jjc_info(_ArenaInfoBase):
    @property
    def use_cache(self) -> bool:
        return bool(self.get_config("jjc_info_cache"))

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
        limit_info = info.update_deck_times_limit
        if limit_info.round_times == limit_info.round_max_limited_times:
            ok_time = db.format_time(db.parse_time(limit_info.round_end_time))
            raise AbortError(f"已达到本轮换防次数上限({limit_info.round_max_limited_times})，请于 {ok_time} 后再试")
        if limit_info.daily_times == limit_info.daily_max_limited_times:
            raise AbortError(f"已达到今日换防次数上限({limit_info.daily_max_limited_times})，请于明日再试")
        msg = f"（{db.format_time(db.parse_time(limit_info.round_end_time))}刷新）" if limit_info.round_times else ""
        self._log(
            f"本轮换防次数：{limit_info.round_times}/{limit_info.round_max_limited_times}{msg}\n"
            f"今日换防次数：{limit_info.daily_times}/{limit_info.daily_max_limited_times}"
        )
