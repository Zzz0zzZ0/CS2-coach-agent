import React, { useState } from "react";
import "./mode-review.css";

const titles = {
  demo_forensic: "优先复看的失利回合",
  tactical_comparison: "首杀后的回合胜率",
  player_coaching: "个人训练 · 首次交火回看",
};

function Source({ sample, sources }) {
  const item = sources.get(sample.source_id);
  if (!item || item.citation !== sample.citation) return <small>来源已变化，请重新核对</small>;
  const outcome = sample.won === true ? "胜" : sample.won === false ? "负" : "";
  return <details className="review-source">
    <summary>
      <span>{sample.match_id && `${sample.match_id} · `}R{sample.round_number} {sample.side} {sample.team} {outcome}</span>
      <span>[{item.citation}]</span>
    </summary>
    <div>
      {sample.events?.map((e, i) => <b key={i}>{e.role === "killer" ? "击杀" : "阵亡"} · tick {e.tick ?? "未知"}　</b>)}
      <p>{item.content}</p>
      <small>{item.source_id}</small>
      {sample.dataset_version && <small>{sample.parser_version} · 数据批次 {sample.dataset_version}</small>}
    </div>
  </details>;
}

function SampleGroup({ label, group, sources }) {
  return <article className="review-stat">
    <span>{label}</span>
    <strong>{group.known ? group.rate_pct + "%" : "暂无可比结果"}</strong>
    <small>{group.wins} 胜 / {group.known} 个已知结果 · 未知 {group.unknown}</small>
    {group.samples.length > 0 && <details className="review-rounds">
      <summary>核对全部 {group.samples.length} 局</summary>
      {group.samples.map(s => <Source key={s.source_id} sample={s} sources={sources} />)}
    </details>}
  </article>;
}

function Comparison({ items, sources }) {
  const [selection, setSelection] = useState(0);
  if (!items.length) return <p>本场没有可核对队伍与阵营的首杀样本。</p>;
  const item = items[selection];
  return <>
    <div className="review-tabs" aria-label="队伍与阵营">
      {items.map((row, i) => <button key={i} type="button" aria-pressed={i === selection}
        onClick={() => setSelection(i)}>{row.team} · {row.side}</button>)}
    </div>
    <div key={selection}>
      <div className="review-stats">
        <SampleGroup label="本场" group={item.current} sources={sources} />
        <SampleGroup label="同队历史" group={item.history} sources={sources} />
        <SampleGroup label="同图其他队 · 仅供参考" group={item.peers} sources={sources} />
      </div>
      <p className="review-action">{item.delta_pp == null ? "同条件已知结果不足，不计算差值。" :
        `本场与同队历史相差 ${item.delta_pp > 0 ? "+" : ""}${item.delta_pp} 个百分点。`} {item.action}</p>
    </div>
  </>;
}

function Training({ players, sources }) {
  const [team, setTeam] = useState("");
  const [id, setId] = useState("");
  if (!players.length) return <p>缺少稳定的选手身份，无法生成个人任务。</p>;
  const roster = players.filter(p => p.team === team);
  const player = roster.find(p => p.steamid === id);
  return <>
    <div className="review-tabs">
      <select aria-label="训练队伍" value={team} onChange={e => { setTeam(e.target.value); setId(""); }}>
        <option value="">选择训练队伍</option>
        {[...new Set(players.map(p => p.team))].map(t => <option key={t}>{t}</option>)}
      </select>
      <select aria-label="训练选手" value={id} disabled={!team} onChange={e => setId(e.target.value)}>
        <option value="">选择选手与 Steam ID</option>
        {roster.map(p => <option key={p.steamid} value={p.steamid}>{p.name} · {p.steamid}</option>)}
      </select>
    </div>
    {player && <div key={team + id}>
      <h3>{player.name} · 参赛 {player.participated} 局</h3>
      <p>有击杀或阵亡记录 {player.count} 局，交火归属未知 {player.unknown} 局。</p>
      <p className="review-action">{player.action}</p>
      <div className="review-grid">{player.involvement.map(s => <Source key={s.source_id} sample={s} sources={sources} />)}</div>
      <details className="review-rounds"><summary>核对全部参赛回合</summary>
        <div className="review-grid">{player.participation.map(s => <Source key={s.source_id} sample={s} sources={sources} />)}</div>
      </details>
    </div>}
  </>;
}

export function reportSources(analysis) {
  const review = analysis?.review;
  const current = analysis?.current_evidence || [];
  const retrieval = analysis?.retrieval_evidence || [];
  const history = review?.version === "mode-review-v1" && Array.isArray(review.history_sources)
    ? review.history_sources : [];
  return [
    ...current.map((s, i) => ({ ...s, citation: review?.current_citations?.[s.source_id] || "C" + (i + 1) })),
    ...retrieval.map((s, i) => ({ ...s, citation: "E" + (i + 1) })),
    ...history.map(s => ({ ...s, citation: s.metadata?.citation })),
  ];
}

export default function ModeReview({ analysis, evidenceItems }) {
  const review = analysis.review;
  if (review?.version !== "mode-review-v1" || !titles[review.mode]) return null;
  const sources = new Map(evidenceItems.map(s => [s.source_id, s]));
  const checks = analysis.verification_report?.checks || [];
  const verified = ["mode_review", "source_evidence", "source_metrics"].every(id =>
    checks.some(c => c.id === id && c.status === "pass"));
  return <section className="mode-review card" aria-label="模式复盘">
    <div className="section-heading"><div><p className="eyebrow">ROUND REVIEW / {review.map}</p>
      <h2>{titles[review.mode]}</h2></div><span className="chip">{review.items?.length || 0} {review.mode === "player_coaching" ? "人" : "项"}</span></div>
    {!verified ? <p>条目与来源的一致性尚未通过核验，暂不展示。</p> : <>
      <p className="question-note">{review.note}</p>
      {review.mode === "demo_forensic" && (!review.items.length ? <p>没有可确认的首杀后或下包后失利回合。</p> :
        <div className="review-grid">{review.items.map(s => <article className="review-stat" key={s.source_id + s.metric}>
          <h3>R{s.round_number} · {s.team} {s.metric === "opening" ? "首杀" : "下包"}后失利</h3>
          <small>{s.winner} 获胜 · 本场同项转化 {s.wins}/{s.known} · 未知 {s.unknown}</small>
          <p>{s.action}</p><Source sample={s} sources={sources} />
        </article>)}</div>)}
      {review.mode === "player_coaching" && <Training players={review.items} sources={sources} />}
      {review.mode === "tactical_comparison" && <Comparison items={review.items} sources={sources} />}
    </>}
  </section>;
}
