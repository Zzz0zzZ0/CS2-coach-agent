import React, { useEffect, useState } from "react";
import { getOpenings } from "./api";

const groups = { current: "本场", history: "同队样本", peers: "同图其他队" };
const exclusions = {
  low_equip: "CT 人均装备不足 4,000", early_end: "回合提前结束", uncertain_boundary: "边界不确定",
  roster_identity: "阵容不完整", team_or_side: "队伍或阵营不确定", unknown_position: "地点缺失",
  alive_mismatch: "存活记录冲突", unknown_equip: "装备未知", pause_in_opening: "开局暂停",
  ambiguous_team: "队伍身份不确定", unknown_death_identity: "死亡记录身份不明",
};
const libraryNotes = {
  unavailable: "未加载历史库，仅显示本场。",
  invalid: "历史库无法通过校验，仅显示本场。",
  identity_missing: "无法排除同一系列比赛，仅显示本场。",
};

function Rounds({ group, place, currentRounds }) {
  const [filter, setFilter] = useState("all");
  const samples = group.samples.filter(s => filter === "all" || s.hits.includes(place) === (filter === "yes"));
  return <>
    <div className="review-tabs">
      {Object.entries({ all: "全部合格回合", yes: "命中", no: "未命中" }).map(([value, label]) =>
        <button type="button" key={value} aria-pressed={filter === value} onClick={() => setFilter(value)}>{label}</button>)}
    </div>
    <div className="review-grid">
      {samples.map(row => {
        const round = currentRounds?.find(r => r.round_number === row.real_round);
        return <details key={row.map_uid + "/" + row.real_round} className="review-source">
          <summary>
            <span>{row.team} · R{row.real_round} </span>
            <span>{row.hits.includes(place) ? "命中" : "未命中"} · {row.live_places.filter(p => p === place).length} 人</span>
          </summary>
          <div>
            <small>{row.match_id} · {row.map_name} · 补丁 {row.patch || "未知"}</small>
            <p>解冻 · tick {row.freeze_end} · CT 人均装备 {row.ct_eq}</p>
            <p>15 秒 · tick {row.tick} · 存活 CT {row.alive} 人</p>
            <p>{row.live_places.join(" / ") || "无存活 CT"}</p>
            {round?.kill_sequence?.filter(e => e.tick != null && e.tick >= row.freeze_end && e.tick <= row.tick)
              .map((e, i) => <small key={i}>+{((e.tick - row.freeze_end) / 64).toFixed(2)} 秒 · {e.killer} → {e.victim}</small>)}
          </div>
        </details>;
      })}
    </div>
    {!samples.length && <p>当前筛选下没有回合。</p>}
  </>;
}

function Comparison({ report, place, rounds }) {
  const [group, setGroup] = useState("current");
  const data = report[group];
  const delta = report.delta_pp[place];
  const available = report.library_status === "available";
  return <>
    <p className="question-note">{libraryNotes[report.library_status] || (report.scope === "undated_library"
      ? "开赛时间未核实。库内样本已排除本场，可能包含之后的比赛，仅供描述。"
      : "同队样本取开赛前最近五场合格同图比赛，其他队另列。")}</p>
    <div className="review-stats">
      {Object.entries(groups).filter(([key]) => key === "current" || available).map(([key, title]) => {
        const stats = report[key], value = stats.conditions[place];
        return <button type="button" key={key} className="review-stat" aria-pressed={key === group}
          onClick={() => setGroup(key)}>
          {title}<strong>{value.pct == null ? "暂无样本" : value.pct + "%"}</strong>
          <small>{value.hits} / {stats.rounds} 局 · {stats.matches} 场 · 排除 {stats.excluded} 局</small>
        </button>;
      })}
    </div>
    {delta != null && <p>本场比同队历史{delta > 0 ? "高" : delta < 0 ? "低" : "相差"} {Math.abs(delta)} 个百分点。</p>}
    <p className="review-action">{groups[group]} · {data.rounds} 个合格回合 · {place} 至少 {data.conditions[place].threshold} 人
      {Object.entries(data.reasons).map(([reason, count]) =>
        <small key={reason}>{exclusions[reason] || reason} · {count} 局</small>)}
      {report.unassigned_rounds.map(r => <small key={r.round}>本场 R{r.round} 无法归属队伍 · {r.reasons.map(s => exclusions[s] || s).join("、")}</small>)}
    </p>
    <Rounds key={group} group={data} place={place} currentRounds={group === "current" ? rounds : null} />
  </>;
}

export default function OpeningReview({ taskId, rounds }) {
  const [options, setOptions] = useState(null);
  const [team, setTeam] = useState("");
  const [place, setPlace] = useState("");
  const [report, setReport] = useState(null);
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    setFailed(false);
    getOpenings(taskId, team, controller.signal).then(result => {
      if (controller.signal.aborted) return;
      if (team) setReport(result);
      else if (result) {
        setOptions(result);
        setPlace(Object.keys(result.conditions)[0]);
        setTeam(result.teams[0] || "");
      }
    }).catch(() => { if (!controller.signal.aborted) setFailed(true); });
    return () => controller.abort();
  }, [taskId, team, attempt]);

  if (!options && !failed) return null;
  return <section className="mode-review card" aria-label="CT 开局对照">
    <div className="section-heading"><div><p className="eyebrow">CT OPENINGS / {options?.map_name}</p>
      <h2>解冻后 15 秒 · CT 开局对照</h2></div><span className="chip">5 对 5 · 人均装备 ≥ 4,000</span></div>
    {options && <div className="review-tabs">
      <select aria-label="CT 观察队伍" value={team} onChange={e => { setReport(null); setTeam(e.target.value); }}>
        {options.teams.map(t => <option key={t}>{t}</option>)}
      </select>
      {Object.entries(options.conditions).map(([key, minimum]) => <button type="button" key={key}
        aria-pressed={place === key} onClick={() => setPlace(key)}>{key} ≥ {minimum} 人</button>)}
    </div>}
    {failed ? <div className="review-tabs" role="alert">读取开局记录失败
      <button type="button" onClick={() => setAttempt(i => i + 1)}>重试</button></div> :
      !team ? <p>当前录像没有可确认的 CT 队伍。</p> :
      report?.team === team ? <Comparison key={team + place} report={report} place={place} rounds={rounds} /> :
      <p role="status">正在核对开局样本…</p>}
  </section>;
}
