import asyncio
import os
from itertools import combinations
from io import BytesIO
from typing import List, Optional, Tuple

from PIL import Image

from hoshino import Service, priv

# Initialize the core package before importing db; database imports apiclient
# during module setup and otherwise enters a core <-> db initialization cycle.
from .autopcr.core import apiclient as _apiclient
from .autopcr.db.database import db
from .autopcr.jjc_server.jjc import (
    JJCHotTeam,
    JJCRecord,
    JJCRecordManager,
    eJJCStatus,
    format_matrix_text,
    format_pjjc_blind_groups_text,
    format_team_name,
    instance as jjc_server,
    instance_jp as jjc_server_jp,
)
from .autopcr.util import aiorequests
from .autopcr.util.draw import instance as drawer
from .autopcr.util.draw_table import outp_b64
from .autopcr.util.jp_support import (
    canonicalize_jp_unit_id,
    is_jp_playable_unit,
    resolve_unit_name,
)
from .autopcr.util.roster import roster
from .server import BotEvent, wrap_hoshino_event

jjc_server.configure_simulator(
    os.getenv("AUTOPCR_JJC_SIMULATOR_URL", "http://localhost:8080")
)
jjc_server_jp.configure_simulator(
    os.getenv("AUTOPCR_JJC_SIMULATOR_URL_JP", "http://mzq-server-jp:8080"),
    batch_size=4,
    timeout=240,
)

prefix = "#"
BLIND_MAX_DEFEND_TEAMS = 8

sv_help = f"""
国服：
- {prefix}jjc模拟 角色1 角色2 vs 角色A 角色B
- {prefix}jjc建议 角色1 角色2 角色3 ...
- {prefix}jjc盲打 角色1 角色2 ...（每5个角色一队）
- {prefix}jjc矩阵 角色... vs 角色...（左右各每5个角色一队）
- {prefix}pjjc盲打 角色1 角色2 ...（每5个角色一队，至少3队）
- {prefix}jjc热门防守 / {prefix}jjc热门进攻
- {prefix}pjjc热门防守 / {prefix}pjjc热门进攻
日服：
- {prefix}rjjc模拟 角色1 角色2 vs 角色A 角色B
- {prefix}rjjc建议 角色1 角色2 角色3 ...
- {prefix}rjjc盲打 角色1 角色2 ...（每5个角色一队）
- {prefix}rjjc矩阵 角色... vs 角色...（左右各每5个角色一队）
- {prefix}prjjc盲打 角色1 角色2 ...（每5个角色一队，至少3队）
- {prefix}rjjc热门防守 / {prefix}rjjc热门进攻
- {prefix}prjjc热门防守 / {prefix}prjjc热门进攻
""".strip()

sv = Service(
    name="jjc模拟",
    use_priv=priv.NORMAL,
    manage_priv=priv.ADMIN,
    visible=False,
    enable_on_default=False,
    bundle="pcr工具",
    help_=sv_help,
)


def _normalize_team_ids(units: List[int], *, is_jp: bool) -> Tuple[List[int], List[int]]:
    if not is_jp:
        return list(units), []
    mapped = [canonicalize_jp_unit_id(uid) for uid in units]
    invalid = [uid for uid in mapped if not is_jp_playable_unit(uid)]
    return mapped, invalid


def _format_invalid_jp(invalid: List[int]) -> str:
    names = " ".join(resolve_unit_name(uid, prefer_jp=True) for uid in invalid)
    return f"日服暂无角色: {names}"


async def _parse_text_team(
    raw: str,
    botev: BotEvent,
    *,
    is_jp: bool,
) -> List[int]:
    unit_ids, unknown_units = roster.parse_team(raw)
    if unknown_units:
        await botev.finish(f"未知昵称{unknown_units}")
    mapped, invalid = _normalize_team_ids(unit_ids, is_jp=is_jp)
    if invalid:
        await botev.finish(_format_invalid_jp(invalid))
    return mapped


async def _parse_defend_teams(
    botev: BotEvent,
    *,
    is_jp: bool = False,
) -> List[List[int]]:
    """Resolve defend teams from either images or plain text."""
    defends: List[List[int]] = []
    img_urls = await botev.image()
    if img_urls:
        from .autopcr.util.unit_recognizer import instance as unit_recognizer

        for idx, img_url in enumerate(img_urls):
            try:
                response = await aiorequests.get(img_url, timeout=30)
                response.raise_for_status()
                image = Image.open(BytesIO(await response.content))
            except Exception as e:
                await botev.send(f"图片{idx + 1}下载失败: {e}")
                continue
            try:
                box, summary = await unit_recognizer.recognize(image)
            finally:
                image.close()
            await botev.send(f"图片{idx + 1}识别结果: {summary}")
            if not box:
                await botev.finish(f"图片{idx + 1}未识别到任何队伍！")
            for team in box:
                mapped, invalid = _normalize_team_ids(team, is_jp=is_jp)
                if invalid:
                    await botev.finish(_format_invalid_jp(invalid))
                defends.append(mapped)
    else:
        msg = "".join(await botev.message())
        enemy_ids = await _parse_text_team(msg, botev, is_jp=is_jp)
        defends = [enemy_ids[i : i + 5] for i in range(0, len(enemy_ids), 5)]

    if not defends:
        await botev.finish("未识别到任何队伍！")

    return [
        [unit_id if unit_id > 100000 else unit_id * 100 + 1 for unit_id in defend]
        for defend in defends
    ]


async def _format_pjjc_candidates(
    candidate: List[List[JJCRecord]],
    limit: int = 5,
    *,
    prefer_jp: bool = False,
) -> Tuple[List[str], Optional[Image.Image]]:
    """Convert already-ranked PJJC recommendation groups to Bot output."""
    top = candidate[:limit]
    if not top:
        return [], None
    formatted = []
    for result_tuple in top:
        desc_parts = [
            res.description(include_attack=True, include_defend=False, prefer_jp=prefer_jp)
            for res in result_tuple
        ]
        formatted.append("\n".join(desc_parts))

    img = await drawer.draw_pjjc_suggestion(top)
    return formatted, img


def _format_hot_teams(
    title: str,
    teams: List[JJCHotTeam],
    limit: int = 8,
    *,
    prefer_jp: bool = False,
) -> str:
    if not teams:
        return f"{title}\n暂无数据"
    lines = [title]
    for idx, item in enumerate(teams[:limit], 1):
        lines.append(
            f"{idx}. ({item.count}次) {format_team_name(item.team, prefer_jp=prefer_jp)}"
        )
    return "\n".join(lines)


def _build_pjjc_hot_combinations(
    teams: List[JJCHotTeam],
    limit: int = 8,
) -> List[Tuple[int, Tuple[JJCHotTeam, JJCHotTeam, JJCHotTeam]]]:
    candidates: List[Tuple[int, Tuple[JJCHotTeam, JJCHotTeam, JJCHotTeam]]] = []
    for combo in combinations(teams, 3):
        team_a, team_b, team_c = combo
        units = set(team_a.team)
        if units & set(team_b.team):
            continue
        units |= set(team_b.team)
        if units & set(team_c.team):
            continue
        score = team_a.count + team_b.count + team_c.count
        candidates.append((score, combo))

    candidates.sort(
        key=lambda item: (
            -item[0],
            -item[1][0].count,
            -item[1][1].count,
            -item[1][2].count,
        )
    )
    return candidates[:limit]


def _format_pjjc_hot_combinations(
    title: str,
    combos: List[Tuple[int, Tuple[JJCHotTeam, JJCHotTeam, JJCHotTeam]]],
    *,
    prefer_jp: bool = False,
) -> str:
    if not combos:
        return f"{title}\n暂无可用组合"
    lines = [title]
    for idx, (score, combo) in enumerate(combos, 1):
        lines.append(f"{idx}. 总查询{score}次")
        for i, item in enumerate(combo, 1):
            lines.append(
                f"  {i}队({item.count}次): {format_team_name(item.team, prefer_jp=prefer_jp)}"
            )
    return "\n".join(lines)


async def _handle_hot_teams(
    botev: BotEvent,
    manager: JJCRecordManager,
    *,
    is_attack: bool,
    is_pjjc: bool,
    is_jp: bool,
) -> None:
    srv_tag = "日服" if is_jp else ""
    mode_tag = "PJJC" if is_pjjc else "JJC"
    kind_tag = "进攻" if is_attack else "防守"
    limit = 32 if is_pjjc else 8
    teams = (
        await manager.get_hot_attack_teams(days=7, limit=limit)
        if is_attack
        else await manager.get_hot_defend_teams(days=7, limit=limit)
    )
    if is_pjjc:
        combos = _build_pjjc_hot_combinations(teams, limit=8)
        title = f"近7天{srv_tag}{mode_tag}热门{kind_tag}组合 Top 8"
        await botev.send(_format_pjjc_hot_combinations(title, combos, prefer_jp=is_jp))
    else:
        title = f"近7天{srv_tag}{mode_tag}热门{kind_tag} Top 8"
        await botev.send(_format_hot_teams(title, teams, limit=8, prefer_jp=is_jp))


async def _handle_jjc_blind(
    botev: BotEvent,
    manager: JJCRecordManager,
    *,
    is_jp: bool,
) -> None:
    defends = await _parse_defend_teams(botev, is_jp=is_jp)
    attacks = await asyncio.gather(
        *[manager.pick_confidence_attack_team(defend) for defend in defends]
    )
    teams = await manager.get_hot_attack_teams(days=7, limit=8)
    attacks.append([t.team for t in teams])
    if attacks or teams:
        def_str = "\n".join(format_team_name(deck, prefer_jp=is_jp) for deck in defends)
        counts = "+".join(str(len(team)) for team in attacks)
        await botev.send(
            f"防守方「{def_str}」\n根据历史数据分析，筛选了{counts}支进攻队伍，正在组合中..."
        )
    attacks = [list(team) for team in dict.fromkeys(tuple(team) for group in attacks for team in group)]
    if not attacks:
        await botev.finish("未筛到可用的进攻队伍")

    result = await manager.build_jjc_matrix(attacks=attacks, defends=defends)
    result = result.truncate(8)
    await botev.send(format_matrix_text(result=result, prefer_jp=is_jp))
    matrix_img = await drawer.draw_jjc_blind_matrix(result=result)
    await botev.send(outp_b64(matrix_img))


async def _handle_jjc_direct_matrix(
    botev: BotEvent,
    manager: JJCRecordManager,
    *,
    is_jp: bool,
) -> None:
    msg = "".join(await botev.message()).split("vs")
    if len(msg) != 2:
        await botev.finish("请指定双方角色，格式如：角色1 角色2 vs 角色A 角色B")

    attack_ids = await _parse_text_team(msg[0], botev, is_jp=is_jp)
    defend_ids = await _parse_text_team(msg[1], botev, is_jp=is_jp)
    attacks = [attack_ids[i : i + 5] for i in range(0, len(attack_ids), 5)]
    defends = [defend_ids[i : i + 5] for i in range(0, len(defend_ids), 5)]

    if not attacks or not defends:
        await botev.finish("请指定双方角色，格式如：角色1 角色2 vs 角色A 角色B")

    if len(attacks) > BLIND_MAX_DEFEND_TEAMS or len(defends) > BLIND_MAX_DEFEND_TEAMS:
        await botev.finish(f"jjc矩阵进攻和防守阵容数量都不能超过{BLIND_MAX_DEFEND_TEAMS}队")
    pair_count = len(attacks) * len(defends)
    await botev.send(
        f"识别到进攻{len(attacks)}队、防守{len(defends)}队，开始计算矩阵，共{pair_count}组对阵..."
    )
    result = await manager.build_jjc_matrix(attacks=attacks, defends=defends)
    await botev.send(format_matrix_text(result=result, prefer_jp=is_jp))
    matrix_img = await drawer.draw_jjc_blind_matrix(result=result)
    await botev.send(outp_b64(matrix_img))


async def _handle_pjjc_blind(
    botev: BotEvent,
    manager: JJCRecordManager,
    *,
    is_jp: bool,
) -> None:
    defends = await _parse_defend_teams(botev, is_jp=is_jp)
    attacks = await asyncio.gather(
        *[manager.pick_confidence_attack_team(defend) for defend in defends]
    )
    teams = await manager.get_hot_attack_teams(days=7, limit=8)
    attacks.append([t.team for t in teams])
    if attacks:
        def_str = "\n".join(format_team_name(deck, prefer_jp=is_jp) for deck in defends)
        counts = "+".join(str(len(team)) for team in attacks)
        await botev.send(
            f"防守方「{def_str}」\n根据历史数据分析，筛选了{counts}支进攻队伍，正在组合中..."
        )
    attacks = [list(team) for team in dict.fromkeys(tuple(team) for group in attacks for team in group)]
    if not attacks:
        await botev.finish("未筛到可用的进攻队伍")

    result = await manager.build_pjjc_matrix(attacks=attacks, defends=defends)
    if not result.attacks:
        await botev.finish("未找到角色无冲突的三队组合")

    result = result.truncate(8)
    await botev.send(format_pjjc_blind_groups_text(result=result, prefer_jp=is_jp))
    pjjc_img = await drawer.draw_pjjc_blind_matrix(result=result)
    await botev.send(outp_b64(pjjc_img))


async def _handle_jjc_suggestion(
    botev: BotEvent,
    manager: JJCRecordManager,
    *,
    is_jp: bool,
) -> None:
    defends = await _parse_defend_teams(botev, is_jp=is_jp)
    if len(defends) > 3:
        await botev.finish("JJC/PJJC建议最多支持3队防守阵容")
        return
    if any(len(team) != 5 or len(set(team)) != 5 for team in defends):
        await botev.finish("每队请选择5位不同的角色")
        return

    if len(defends) == 1:
        enemy_ids = defends[0]
        using_fallback = is_jp and manager.uses_jp_fallback(enemy_ids)
        hint = (
            "含模型词表外日服新角色，正在通过同定位替身召回与日服候选池实机模拟..."
            if using_fallback
            else "正在获取建议..."
        )
        await botev.send(f"防守方「{format_team_name(enemy_ids, prefer_jp=is_jp)}」\n{hint}")
        try:
            results = await manager.get_attack_recommendations(enemy_ids)
        except Exception as exc:
            await botev.finish(f"获取JJC建议失败: {exc}")
            return

        if not results:
            if using_fallback:
                await botev.finish(
                    "未找到 80%+ 胜率拆法（已通过替身召回与日服候选池实机模拟，可用 #rjjc模拟 手动测试并沉淀新进攻队）"
                )
            await botev.finish("未找到可行的拆法")
        msg = "推荐拆法:\n" + "\n".join(
            result.description(include_attack=True, include_defend=False, prefer_jp=is_jp)
            for result in results[:10]
        )
        await botev.send(msg)
        img = await drawer.draw_jjc_suggestion(results[:10])
        await botev.send(outp_b64(img))
    else:
        using_fallback = is_jp and any(manager.uses_jp_fallback(deck) for deck in defends)
        hint = (
            "含模型词表外日服新角色，正在通过同定位替身召回与日服候选池实机模拟..."
            if using_fallback
            else "正在获取建议..."
        )
        def_str = "\n".join(format_team_name(deck, prefer_jp=is_jp) for deck in defends)
        await botev.send(f"防守方「{def_str}」\n{hint}")
        try:
            candidates = await manager.get_pjjc_recommendations(defends)
        except Exception as exc:
            await botev.finish(f"获取PJJC建议失败: {exc}")
            return
        msg, img = await _format_pjjc_candidates(candidates, prefer_jp=is_jp)
        if not msg:
            if using_fallback:
                await botev.finish(
                    "未找到可行的无冲三队拆法（已通过替身召回与日服候选池实机模拟，可用 #rjjc模拟 手动测试并沉淀新进攻队）"
                )
            await botev.finish("未找到可行的拆法")
        await botev.send("\n\n".join(msg))
        await botev.send(outp_b64(img))


async def _handle_jjc_simulator(
    botev: BotEvent,
    manager: JJCRecordManager,
    *,
    is_jp: bool,
) -> None:
    msg = "".join(await botev.message()).split("vs")
    if len(msg) != 2:
        await botev.finish("请指定双方角色，格式如：角色1 角色2 vs 角色A 角色B")

    player_raw = await _parse_text_team(msg[0], botev, is_jp=is_jp)
    enemy_raw = await _parse_text_team(msg[1], botev, is_jp=is_jp)
    if not player_raw or not enemy_raw:
        await botev.finish("请指定双方角色，格式如：角色1 角色2 vs 角色A 角色B")
    if (
        len(player_raw) > 5
        or len(enemy_raw) > 5
        or len(player_raw) != len(set(player_raw))
        or len(enemy_raw) != len(set(enemy_raw))
    ):
        await botev.finish("每方最多选择5位不重复的角色")

    player_ids = [i if i > 100000 else i * 100 + 1 for i in player_raw]
    enemy_ids = [i if i > 100000 else i * 100 + 1 for i in enemy_raw]

    results = await manager.simulate_battle_multiple(player_ids, enemy_ids, use_cache=False)

    attack_names = format_team_name(player_ids, prefer_jp=is_jp)
    defense_names = format_team_name(enemy_ids, prefer_jp=is_jp)

    summary = f"{attack_names} vs {defense_names}\n" + "\n".join(
        f"耗时 {result.duration:.1f}s | 结果 {eJJCStatus(result.result).name}"
        for result in results.results
    )
    await botev.send(summary)

    img = await drawer.draw_jjc_vs(results.results)
    await botev.send(outp_b64(img))


def _register_jjc_commands(
    jjc_tag: str,
    pjjc_tag: str,
    manager: JJCRecordManager,
    *,
    is_jp: bool,
) -> None:
    def _bind(handler, name: str, **kwargs):
        @wrap_hoshino_event
        async def _entry(botev: BotEvent):
            await handler(botev, manager, is_jp=is_jp, **kwargs)

        _entry.__name__ = name
        return _entry

    sv.on_fullmatch(f"{prefix}{jjc_tag}热门防守")(
        _bind(_handle_hot_teams, f"{jjc_tag}_hot_defend", is_attack=False, is_pjjc=False)
    )
    sv.on_fullmatch(f"{prefix}{jjc_tag}热门进攻")(
        _bind(_handle_hot_teams, f"{jjc_tag}_hot_attack", is_attack=True, is_pjjc=False)
    )
    sv.on_fullmatch(f"{prefix}{pjjc_tag}热门防守")(
        _bind(_handle_hot_teams, f"{pjjc_tag}_hot_defend", is_attack=False, is_pjjc=True)
    )
    sv.on_fullmatch(f"{prefix}{pjjc_tag}热门进攻")(
        _bind(_handle_hot_teams, f"{pjjc_tag}_hot_attack", is_attack=True, is_pjjc=True)
    )
    sv.on_prefix(f"{prefix}{jjc_tag}盲打")(_bind(_handle_jjc_blind, f"{jjc_tag}_blind"))
    sv.on_prefix(f"{prefix}{jjc_tag}矩阵")(_bind(_handle_jjc_direct_matrix, f"{jjc_tag}_matrix"))
    sv.on_prefix(f"{prefix}{pjjc_tag}盲打")(_bind(_handle_pjjc_blind, f"{pjjc_tag}_blind"))
    sv.on_prefix(f"{prefix}{jjc_tag}建议")(_bind(_handle_jjc_suggestion, f"{jjc_tag}_suggestion"))
    sv.on_prefix(f"{prefix}{jjc_tag}模拟")(_bind(_handle_jjc_simulator, f"{jjc_tag}_simulator"))


_register_jjc_commands("jjc", "pjjc", jjc_server, is_jp=False)
_register_jjc_commands("rjjc", "prjjc", jjc_server_jp, is_jp=True)
