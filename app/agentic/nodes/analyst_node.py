import asyncio
import logging
from app.services.mode_review import build_review, render_review
from app.agentic.states import GraphState

logger = logging.getLogger(__name__)


def _format_conversions(values: dict) -> str:
    return "；".join(
        f"{team} {item['round_wins']}/{item.get('known_outcomes', item['attempts'])}"
        + (f"（{item['conversion_pct']}%）" if item['conversion_pct'] is not None else "（胜率不可用）")
        + (f"，共 {item['attempts']} 次机会、{item['unknown_outcomes']} 次结果未知"
           if item.get('unknown_outcomes') else "")
        for team, item in values.items()
    ) or "不可用"


def render_analyst_report(match: dict, metrics: dict) -> str:
    score = "：".join(
        f"{team} {wins}" for team, wins in metrics.get("rounds_won_by_team", {}).items()
    ) or "不可用"
    side_splits = "；".join(
        f"{team}（" + "，".join(f"{side} {wins}" for side, wins in values.items()) + "）"
        for team, values in metrics.get("rounds_won_by_team_and_side", {}).items()
    ) or "不可用"
    grenade_types = "，".join(
        f"{kind} {count}" for kind, count in metrics.get("grenades_by_type", {}).items()
    ) or "不可用"
    plants = "；".join(
        f"{team} {count}" for team, count in metrics.get("plants_by_team", {}).items()
    ) or "不可用"
    defuses = "；".join(
        f"{team} {count}" for team, count in metrics.get("defuses_by_team", {}).items()
    ) or "0"
    flash_total = metrics.get("flash_blinds_total", 0)
    if flash_total:
        flash_summary = (
            f"共记录 {flash_total} 次受闪：对手受闪 "
            f"{metrics.get('enemy_flash_blinds_by_team', {})}，己方受闪（含自己） "
            f"{metrics.get('team_flash_blinds_by_team', {})}；该指标描述命中，不单独证明战术质量"
        )
    else:
        flash_summary = "当前解析结果未提供闪光致盲事件，不能据此评价闪光质量"

    report = (
        "**比赛概况**\n"
        f"- 地图 {match.get('map_name', 'Unknown')}，共 "
        f"{metrics.get('rounds_total', 0)} 回合；比分 {score}。有效战斗击杀 "
        f"{metrics.get('kills_total', 0)} 次。[C1]\n"
        f"- 各队按实际攻守方拆分的胜局为：{side_splits}。[C1]\n\n"
        "**关键转化**\n"
        f"- 首杀后回合胜率：{_format_conversions(metrics.get('opening_duels_by_team', {}))}。[C1]\n"
        f"- 下包后回合胜率：{_format_conversions(metrics.get('post_plant_by_team', {}))}。[C1]\n\n"
        "**道具与下包**\n"
        f"- 共记录 {metrics.get('grenades_total', 0)} 次投掷：{grenade_types}；投掷次数只代表使用量，不代表效果。[C1]\n"
        f"- 共记录 {metrics.get('plants_total', 0)} 次下包（{plants}）；拆包胜局（{defuses}）。[C1]\n\n"
        "**数据缺口**\n"
        f"- {flash_summary}。站位、沟通和战术意图也不能仅由上述计数确定。[C1]"
    )
    uncertain = [str(r["round_number"]) for r in metrics.get("round_summaries", [])
                 if r.get("window_status") in ("missing_freeze", "ambiguous_freeze")]
    if uncertain:
        report += "\n- 回合 " + "、".join(uncertain) + " 无可靠解冻时间，事件指标不可用。以上事件数仅覆盖可核对的回合。[C1]"
    return report


def create_analyst_node(llm, graph_client=None):
    async def node_analyst(state: GraphState) -> dict:
        logger.info(">>> 执行图节点: [Analyst] 生成确定性比赛事实报告...")
        match, metrics = state.get("match", {}), state.get("metrics", {})
        review = await asyncio.to_thread(
            build_review, state.get("analysis_mode"), match, metrics, state.get("current_evidence", []),
            graph_client, len(state.get("retrieval_evidence", [])), state.get("retrieval_trace", {}).get("dataset_version"))
        return {"review": review, "analyst_report": render_review(review) + render_analyst_report(match, metrics)}
    return node_analyst
