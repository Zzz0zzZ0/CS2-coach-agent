import React, { useEffect, useMemo, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  compareGraphTeams,
  compareGraphPlayers,
  getGraphMaps,
  getGraphPlayers,
  getGraphRound,
  getGraphStats,
  getLlmStatus,
  getLlmBudget,
  getPlayerProfile,
  getSubgraph,
  getTeamTactics,
  getTask,
  retryAnalysis,
  cancelUnclaimed,
  getAnalysisRuns,
  askAnalysis,
  searchGraph,
  saveLlmKey,
  uploadDemo,
} from "./api";
import "./styles.css";
import OpeningReview from "./OpeningReview";
import ModeReview, { reportSources } from "./ModeReview";

const FLOW = ["Parse", "Initialize", "Supervisor", "Tools", "Router", "Retrieve", "Critique", "Analyst", "Coach", "Verifier"];
const FEATURED_TEAMS = ["Falcons", "Spirit", "Vitality", "FURIA", "MOUZ"];
const ROUND_KIND_LABELS = { kill: "击杀", grenade: "道具", flash: "闪白", plant: "下包", tactical_sequence: "战术标签" };
const ROUND_REASON_LABELS = { bomb_defused: "拆包结束", bomb_exploded: "炸弹爆炸", ct_killed: "CT 被淘汰", t_killed: "T 被淘汰", time_ran_out: "时间耗尽" };
const ROUND_OUTCOME_LABELS = { won: "胜", lost: "负", unknown: "未知" };
const ROUND_TACTIC_LABELS = { OPENING_DUEL: "首杀优势", OPENING_LOST: "首杀劣势", TRADE_KILL: "补枪", UTILITY_BURST: "道具爆发", EXECUTE_CANDIDATE: "爆弹候选", POST_PLANT: "下包后", RETAKE_CONTACT: "回防接触" };
const TACTIC_COLUMNS = [
  ["OPENING_DUEL", "首杀回合"],
  ["TRADE_KILL", "补枪"],
  ["UTILITY_BURST", "道具协同"],
  ["EXECUTE_CANDIDATE", "爆弹候选"],
  ["POST_PLANT", "下包后"],
  ["RETAKE_CONTACT", "回防接触"],
];

function formatNumber(value) {
  return new Intl.NumberFormat("en-US").format(value || 0);
}

function statusLabel(status, resultStatus) {
  if (status === "SUCCESS" && resultStatus === "needs_review") return "执行完成 · 质量待审查";
  return { PENDING: "等待确认", QUEUED: "已投递，等待处理", QUEUE_DELAYED: "等待接收时间较长，请检查 Worker", DELIVERY_UNKNOWN: "投递未确认，请先勿重复上传",
    CANCELLED: "已取消", UNKNOWN: "未找到任务或结果已过期", STALLED: "心跳超时，疑似中断", STARTED: "运行中", SUCCESS: "已完成", FAILURE: "失败" }[status] || status || "待提交";
}

function App() {
  const [file, setFile] = useState(null);
  const [mode, setMode] = useState("demo_forensic");
  const [taskId, setTaskId] = useState(() => new URLSearchParams(window.location.search).get("task_id") || "");
  const [task, setTask] = useState(null);
  const [paused, setPaused] = useState(false);
  const [pollError, setPollError] = useState("");
  const finished = ["SUCCESS", "FAILURE", "CANCELLED"].includes(task?.status);
  const [recentRuns, setRecentRuns] = useState([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [llmConfigured, setLlmConfigured] = useState(false);
  const [llmBudget, setLlmBudget] = useState(null);
  const [apiKey, setApiKey] = useState("");
  const [keySaving, setKeySaving] = useState(false);
  const [maps, setMaps] = useState([]);
  const [map, setMap] = useState("");
  const [graphStats, setGraphStats] = useState({});
  const [graph, setGraph] = useState({ nodes: [], edges: [] });
  const [query, setQuery] = useState("猎鹰 Dust2 T侧首杀后胜率");
  const [searchResults, setSearchResults] = useState([]);
  const [relationStatus, setRelationStatus] = useState(null);
  const [coachBrief, setCoachBrief] = useState(null);
  const [roundDetail, setRoundDetail] = useState(null);
  const [roundComparison, setRoundComparison] = useState(null);
  const [roundLoading, setRoundLoading] = useState(false);
  const [teamComparison, setTeamComparison] = useState([]);
  const [playerTeam, setPlayerTeam] = useState(FEATURED_TEAMS[0]);
  const [players, setPlayers] = useState([]);
  const [allPlayers, setAllPlayers] = useState([]);
  const [selectedPlayerId, setSelectedPlayerId] = useState("");
  const [comparisonPlayerId, setComparisonPlayerId] = useState("");
  const [playerProfile, setPlayerProfile] = useState(null);
  const [playerComparison, setPlayerComparison] = useState(null);
  const [comparisonLoading, setComparisonLoading] = useState(false);
  const [comparisonError, setComparisonError] = useState("");
  const [tacticMap, setTacticMap] = useState("");
  const [tacticSide, setTacticSide] = useState("");
  const [tacticOpponent, setTacticOpponent] = useState("");
  const [tacticProfile, setTacticProfile] = useState(null);

  useEffect(() => {
    if (roundDetail) {
      const panel = document.getElementById("round-evidence");
      panel?.scrollIntoView({ block: "start" });
      panel?.focus({ preventScroll: true });
    }
  }, [roundDetail]);

  const analysis = task?.status === "SUCCESS" ? task.result?.analysis || task.result : null;
  const metrics = analysis?.metrics || {};
  const evidenceItems = reportSources(analysis);

  useEffect(() => {
    getLlmStatus()
      .then((data) => setLlmConfigured(Boolean(data.configured)))
      .catch((reason) => setError(reason.message));
  }, []);

  async function refreshBudget() {
    try {
      setLlmBudget(await getLlmBudget());
    } catch {
      setLlmBudget({ status: "unavailable" });
    }
  }

  useEffect(() => { refreshBudget(); }, [task?.status]);

  useEffect(() => {
    getGraphStats().then(setGraphStats).catch(() => setGraphStats({}));
    Promise.all([getGraphMaps(), compareGraphTeams(FEATURED_TEAMS), getGraphPlayers(null, 100)])
      .then(([mapData, comparison, playerData]) => {
        setAllPlayers(playerData.players || []);
        setMaps(mapData.maps || []);
        setTeamComparison(comparison.teams || []);
      })
      .catch((reason) => setError(reason.message));
  }, []);

  useEffect(() => {
    let cancelled = false;
    setSelectedPlayerId("");
    setPlayerProfile(null);
    getGraphPlayers(playerTeam)
      .then((data) => {
        if (cancelled) return;
        const nextPlayers = data.players || [];
        setPlayers(nextPlayers);
        setSelectedPlayerId(nextPlayers[0]?.player_id || "");
        setComparisonPlayerId("");
      })
      .catch((reason) => { if (!cancelled) setError(reason.message); });
    return () => { cancelled = true; };
  }, [playerTeam]);

  useEffect(() => {
    if (!selectedPlayerId) {
      setPlayerProfile(null);
      return undefined;
    }
    let cancelled = false;
    setPlayerProfile(null);
    getPlayerProfile(selectedPlayerId, { mapName: tacticMap, side: tacticSide, opponent: tacticOpponent })
      .then((data) => { if (!cancelled) setPlayerProfile(data.profile || null); })
      .catch((reason) => { if (!cancelled) setError(reason.message); });
    return () => { cancelled = true; };
  }, [selectedPlayerId, tacticMap, tacticSide, tacticOpponent]);

  useEffect(() => {
    setPlayerComparison(null);
    setComparisonError("");
    setComparisonLoading(false);
    if (!selectedPlayerId || !comparisonPlayerId || selectedPlayerId === comparisonPlayerId) return undefined;
    let cancelled = false;
    setComparisonLoading(true);
    compareGraphPlayers([selectedPlayerId, comparisonPlayerId], { mapName: tacticMap, side: tacticSide, opponent: tacticOpponent })
      .then((data) => { if (!cancelled) setPlayerComparison(data); })
      .catch((reason) => { if (!cancelled) setComparisonError(reason.message); })
      .finally(() => { if (!cancelled) setComparisonLoading(false); });
    return () => { cancelled = true; };
  }, [selectedPlayerId, comparisonPlayerId, tacticMap, tacticSide, tacticOpponent]);

  useEffect(() => {
    let cancelled = false;
    getTeamTactics(playerTeam, {
      mapName: tacticMap, side: tacticSide, opponent: tacticOpponent,
    })
      .then((data) => { if (!cancelled) setTacticProfile(data.profile || null); })
      .catch((reason) => { if (!cancelled) setError(reason.message); });
    return () => { cancelled = true; };
  }, [playerTeam, tacticMap, tacticSide, tacticOpponent]);

  useEffect(() => {
    getSubgraph(map).then(setGraph).catch((reason) => setError(reason.message));
  }, [map]);

  useEffect(() => {
    if (!taskId || finished || paused) return undefined;
    const controller = new AbortController();
    let timer;
    let delay = 2000;
    const poll = async () => {
      try {
        const next = await getTask(taskId, controller.signal);
        if (controller.signal.aborted) return;
        setTask(next);
        setPollError("");
        if (["SUCCESS", "FAILURE", "CANCELLED"].includes(next.status)) return;
      } catch (reason) {
        if (controller.signal.aborted) return;
        setPollError(reason.message);
      }
      timer = window.setTimeout(poll, delay);
      delay = Math.min(15000, Math.round(delay * 1.5));
    };
    poll();
    return () => {
      controller.abort();
      window.clearTimeout(timer);
    };
  }, [taskId, finished, paused]);

  useEffect(() => {
    getAnalysisRuns().then(data => setRecentRuns(data.runs || [])).catch(reason => setError(reason.message));
  }, [task?.status]);

  function openRun(id) {
    setPaused(false);
    setPollError("");
    setTask(null);
    setError("");
    setTaskId(id);
    const url = new URL(window.location.href);
    url.searchParams.set("task_id", id);
    window.history.replaceState(null, "", url);
  }

  async function cancelWaiting() {
    if (!window.confirm("取消尚未被 Worker 接收的任务，并清理对应的临时文件？")) return;
    setBusy(true);
    try {
      const updated = await cancelUnclaimed(taskId);
      setTask(current => current?.task_id === updated.task_id ? updated : current);
    } catch (reason) {
      setError(reason.message);
    } finally {
      setBusy(false);
    }
  }

  async function retrySaved() {
    if (!window.confirm("使用已保存的输入重新分析？若已配置模型，可能产生新的用量。")) return;
    setBusy(true);
    try {
      const next = await retryAnalysis(taskId);
      openRun(next.task_id);
      setTask(next);
    } catch (reason) {
      setError(reason.message);
    } finally {
      setBusy(false);
    }
  }

  async function handleSubmit(event) {
    event.preventDefault();
    if (!file) return setError("请选择一个 .dem 文件");
    setBusy(true);
    setError("");
    try {
      const response = await uploadDemo(file, mode);
      openRun(response.task_id);
      setTask({ status: response.status === "delivery_unknown" ? "DELIVERY_UNKNOWN" : "QUEUED", task_id: response.task_id });
    } catch (reason) {
      setError(reason.message);
    } finally {
      setBusy(false);
    }
  }

  async function handleSaveKey(event) {
    event.preventDefault();
    if (!apiKey.trim()) return;
    setKeySaving(true);
    setError("");
    try {
      const response = await saveLlmKey(apiKey.trim());
      setLlmConfigured(Boolean(response.configured));
      setApiKey("");
    } catch (reason) {
      setError(reason.message);
    } finally {
      setKeySaving(false);
    }
  }

  async function handleSearch(event) {
    event.preventDefault();
    if (!query.trim()) return;
    try {
      const response = await searchGraph(query.trim(), map);
      setSearchResults(response.results || []);
      setRelationStatus(response.relation ? { ...response.relation, message: response.message } : null);
      setCoachBrief(response.answer || null);
      setRoundDetail(null);
      setRoundComparison(null);
    } catch (reason) {
      setError(reason.message);
    }
  }

  async function handleRoundSource(sourceId, team) {
    setRoundLoading(true);
    try {
      const response = await getGraphRound(sourceId, team);
      setRoundDetail(response.detail || null);
      setRoundComparison(response.comparison || null);
    } catch (reason) {
      setError(reason.message);
    } finally {
      setRoundLoading(false);
    }
  }

  const graphNodes = useMemo(() => graph.nodes || [], [graph.nodes]);
  const positions = useMemo(() => {
    const width = 760;
    const columns = 4;
    return Object.fromEntries(graphNodes.map((node, index) => [
      node.id,
      { x: 54 + (index % columns) * 218, y: 38 + Math.floor(index / columns) * 52, node },
    ]));
  }, [graphNodes]);

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand"><span className="brand-mark">◈</span><span>CS2 COACH</span><small>TACTICAL INTELLIGENCE CONSOLE</small></div>
        <div className="top-status">{graphStats.available === true && <span className="pulse" />}
          GraphRAG {graphStats.available === true ? "可用" : graphStats.available === false ? "不可用" : "状态未知"}</div>
      </header>

      <main className="page-grid">
        <section className="hero">
          <div><p className="eyebrow">MATCH REVIEW / GRAPH-ENHANCED</p><h1>把 Demo 变成<br /><em>可执行的战术判断。</em></h1><p className="hero-copy">上传一场比赛，查看关键回合与本场证据。历史库可用时，可进一步核对独立比赛样本。</p></div>
          <div className="hero-orbit"><span>DEMO</span><span>RAG</span><span>GRAPH</span><b>CS2</b></div>
        </section>

        <section className="control-card card">
          <div className="section-heading"><div><p className="eyebrow">01 / ANALYZE</p><h2>提交比赛 Demo</h2></div><span className="chip">ASYNC PIPELINE</span></div>
          <div className="llm-key-panel"><div><b>QWEN3.8-FLASH</b><span className={llmConfigured ? "key-ready" : "key-missing"}>{llmConfigured ? "密钥已保存（调用时验证）" : "需要 DashScope Key"}</span></div><form onSubmit={handleSaveKey}><label htmlFor="dashscope-key">DashScope API Key</label><input id="dashscope-key" type="password" autoComplete="off" value={apiKey} onChange={(event) => setApiKey(event.target.value)} placeholder="sk-…（仅保存到本机）" /><button disabled={keySaving || !apiKey.trim()}>{keySaving ? "保存中…" : "保存密钥"}</button></form><small>密钥不会回传到界面、浏览器存储或任务队列；API 与 Worker 在下一次调用时读取。</small>
            <section className="llm-budget" aria-label="模型调用预算">
              <b>{!llmBudget ? "正在读取调用预算…" : llmBudget.status === "unavailable" ? "预算状态暂不可用，请刷新核验" : llmBudget.status === "stopped" ? "模型调用已暂停" : "本地调用预算"}</b>
              {llmBudget?.remaining_local_allowance != null && <span>剩余预留额度 {formatNumber(llmBudget.remaining_local_allowance)} / {formatNumber(llmBudget.token_limit)} token · 已尝试 {llmBudget.calls} / {llmBudget.call_limit} 次</span>}
              {llmBudget?.reported_tokens != null && <span>已报告 {formatNumber(llmBudget.reported_tokens)} token · 尚未结算的预留 {formatNumber(llmBudget.unsettled_allowance)} token</span>}
              {llmBudget?.stop_reason && <span>{({recovery_call_limit_reached: "本次授权复测次数已用完；原失败用量仍保留预留。", pending: "有请求尚未结算；完成后可刷新，若已中断则需核对账单。", request_failed: "请求失败，用量待核对，后续调用已停止。", provider_rejected: "提供商拒绝请求，需核对密钥或额度。", cancelled: "请求已取消，用量待核对。", usage_missing: "提供商未返回用量，后续调用已停止。", estimate_exceeded: "实际用量超过预留，后续调用已停止。", budget_exhausted: "本地预算已用完，分析将采用规则结果。", configuration_mismatch: "预算配置与既有记录不一致，调用已停止。"})[llmBudget.stop_reason] || "调用边界检查未通过，需检查预算记录。"}</span>}
              <small>额度从本地账本启用时累计；提供商剩余免费额度未知。暂停时保留规则分析。</small>
              <button type="button" onClick={refreshBudget}>刷新预算</button>
            </section>
          </div>
          <form onSubmit={handleSubmit} className="upload-form">
            <label className={`dropzone ${file ? "has-file" : ""}`}>
              <input type="file" accept=".dem" onChange={(event) => setFile(event.target.files?.[0] || null)} />
              <span className="drop-icon">↑</span><strong>{file ? file.name : "拖入 .dem 文件，或点击选择"}</strong><small>{file ? `${(file.size / 1024 / 1024).toFixed(1)} MB · ready` : "单文件上传 · 后端 Celery 异步解析"}</small>
            </label>
            <div className="form-row"><label>分析模式<select value={mode} onChange={(event) => setMode(event.target.value)}><option value="demo_forensic">Demo Forensic · 完整复盘</option><option value="tactical_comparison">Tactical Comparison · 战术对照</option><option value="player_coaching">Player Coaching · 个人训练</option></select></label><button className="primary-button" disabled={busy || !file}>{busy ? "提交中…" : "开始分析  ↗"}</button></div>
          </form>
          {recentRuns.length > 0 && <label className="run-history">已保存分析
            <select aria-label="已保存分析" value={taskId} onChange={event => { if (event.target.value) openRun(event.target.value); }}>
              <option value="">选择已有报告</option>
              {!recentRuns.some(run => run.task_id === taskId) && taskId && <option value={taskId}>{taskId}</option>}
              {recentRuns.map(run => <option key={run.task_id} value={run.task_id}>{new Date(run.created_at * 1000).toLocaleString()} · {run.metadata.map || run.metadata.filename || run.metadata.match_id} · {statusLabel(run.status)}</option>)}
            </select>
          </label>}
          {task && <div className="task-line"><span className={`status-dot ${task.status === "SUCCESS" && task.result?.status !== "needs_review" ? "success" : task.status === "FAILURE" || task.result?.status === "needs_review" ? "danger" : ""}`} />任务 {task.task_id} · {statusLabel(task.status, task.result?.status)}</div>}
          {["DELIVERY_UNKNOWN", "QUEUE_DELAYED", "QUEUED"].includes(task?.status) &&
            (task?.metadata?.staged_name || task?.metadata?.retry_of) &&
            <button type="button" disabled={busy} onClick={cancelWaiting}>取消等待中的任务</button>}
          {task?.status === "CANCELLED" && task.metadata?.staged_name && !task.metadata.cleanup_complete &&
            <button type="button" disabled={busy} onClick={cancelWaiting}>重新核对并清理临时文件</button>}
          {task?.metadata?.retry_of && <small>重试来源 {task.metadata.retry_of}</small>}
          {task?.status === "FAILURE" && task.metadata?.payload_sha256 &&
            <button type="button" disabled={busy} onClick={retrySaved}>使用已保存输入重试</button>}
          {taskId && !finished && <div className="task-line">
            <button type="button" onClick={() => setPaused(value => !value)}>{paused ? "继续查询" : "暂停查询"}</button>
            {task?.updated_at && <small>最近更新 {new Date(task.updated_at * 1000).toLocaleTimeString()}</small>}
            {pollError && <span role="status">查询失败 · {pollError}</span>}
          </div>}
        </section>

        <ExecutionTimeline task={task} />

        <section className="metrics-grid"><Metric label="TOTAL ROUNDS" value={metrics.rounds_total} suffix=" rounds" /><Metric label="KILLS" value={metrics.kills_total} /><Metric label="FIRST KILLS" value={metrics.first_kills_total} accent /><Metric label="COACH TOKENS" value={analysis?.model_usage?.total_tokens ?? "—"} text={analysis?.model_usage?.total_tokens == null} /><Metric label="VERIFIER" value={analysis ? analysis.verification_report?.status || "review" : "—"} text /></section>

        {task?.ct_openings_enabled && ["de_mirage", "de_inferno"].includes(analysis?.map_name) &&
          <OpeningReview key={task.task_id} taskId={task.task_id} rounds={metrics.round_summaries} />}
        {analysis?.review && <ModeReview key={task.task_id} analysis={analysis} evidenceItems={evidenceItems} />}

        <section className="report-card card"><div className="section-heading"><div><p className="eyebrow">03 / COACHING REPORT</p><h2>Analyst × Coach</h2></div><span className="chip">EVIDENCE-BOUND</span></div><div className="report-columns"><ReportBlock title="ANALYST / 发生了什么" text={analysis?.analyst_report} empty="提交 Demo 后，这里显示确定性指标与数据报告。" /><ReportBlock title="COACH / 应该怎么做" text={analysis?.coach_advice} empty="Coach 会基于当前 [C#] 与历史 [E#] 证据生成训练建议。" /></div></section>

        {analysis && <ReportVerification verification={analysis.verification_report} />}
        {analysis && task?.storage === "local" && <AnalysisQuestions key={task.task_id} taskId={task.task_id} analysis={analysis} payloadSha256={task.metadata?.payload_sha256} />}

        <section className="graph-card card"><div className="section-heading"><div><p className="eyebrow">04 / GRAPH RAG</p><h2>战术关系图谱</h2></div><div className="stats-inline"><span>{formatNumber(graphStats.nodes)} nodes</span><span>{formatNumber(graphStats.edges)} edges</span><span>{formatNumber(graphStats.tactical_sequences)} sequences</span><span>{formatNumber(graphStats.communities)} communities</span></div></div><div className="graph-toolbar"><select value={map} onChange={(event) => setMap(event.target.value)}><option value="">All maps</option>{maps.map((item) => <option key={item}>{item}</option>)}</select><form onSubmit={handleSearch}><input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="例如：猎鹰 Dust2 T侧首杀后胜率" /><button>Ask Graph</button></form></div><div className="graph-layout"><GraphCanvas positions={positions} edges={graph.edges || []} /><div className="search-results">{relationStatus && <div className="empty-search" role="status">{relationStatus.message}<br /><small>已核查 {relationStatus.checked_rounds || 0} 个回合，匹配 {relationStatus.matched_rounds || 0} 个。{!relationStatus.complete && " 范围或信息尚不完整，不能据此断言关系不存在。"}</small></div>}{coachBrief && <CoachBrief brief={coachBrief} onSource={handleRoundSource} loading={roundLoading} />}{roundDetail && <RoundEvidence detail={roundDetail} comparison={roundComparison} onSource={handleRoundSource} loading={roundLoading} onClose={() => { setRoundDetail(null); setRoundComparison(null); }} />}{searchResults.length ? searchResults.map((item) => <article key={item.source_id} className="raw-evidence"><div className="result-meta">{item.metadata?.community_id || item.metadata?.tactic_type} · {Number(item.score || 0).toFixed(2)}</div><p>{item.content}</p>{item.metadata?.context_level === "verified_relation" && <button onClick={() => handleRoundSource(item.source_id)}>查看回合证据</button>}</article>) : !coachBrief && !relationStatus && <div className="empty-search">输入战队、地图、阵营或对手，检索结构化战术画像与社区摘要。<br /><small>点击简报中的 [G#] 可展开对应回合时间线。</small></div>}</div></div></section>

        <section className="analytics-card card">
          <div className="section-heading"><div><p className="eyebrow">05 / CROSS-MATCH INTELLIGENCE</p><h2>选手画像 × 五队战术对比</h2></div><span className="chip">PER 100 ROUNDS</span></div>
          <div className="analytics-layout">
            <div className="player-pane">
              <div className="analytics-controls">
                <label>战队<select value={playerTeam} onChange={(event) => { setPlayerTeam(event.target.value); setTacticMap(""); setTacticSide(""); setTacticOpponent(""); }}>{FEATURED_TEAMS.map((item) => <option key={item}>{item}</option>)}</select></label>
                <label>选手<select value={selectedPlayerId} onChange={(event) => setSelectedPlayerId(event.target.value)}>{players.map((item) => <option key={item.player_id} value={item.player_id}>{item.name}</option>)}</select></label>
                <label>对比选手<select value={comparisonPlayerId} onChange={(event) => setComparisonPlayerId(event.target.value)}><option value="">不对比</option>{allPlayers.filter((item) => item.player_id !== selectedPlayerId).map((item) => <option key={item.player_id} value={item.player_id}>{item.name} · {item.team}</option>)}</select></label>
              </div>
              <div className="player-context-filters"><select aria-label="选手地图" value={tacticMap} onChange={(event) => setTacticMap(event.target.value)}><option value="">全部地图</option>{tacticProfile?.available_filters.maps.map((item) => <option key={item}>{item}</option>)}</select><select aria-label="选手阵营" value={tacticSide} onChange={(event) => setTacticSide(event.target.value)}><option value="">T + CT</option><option value="T">T</option><option value="CT">CT</option></select><select aria-label="选手对手" value={tacticOpponent} onChange={(event) => setTacticOpponent(event.target.value)}><option value="">全部对手</option>{tacticProfile?.available_filters.opponents.map((item) => <option key={item}>{item}</option>)}</select></div>
              {playerProfile ? <PlayerProfile profile={playerProfile} onSource={handleRoundSource} loading={roundLoading} /> : <div className="empty-search">等待本地图谱返回选手画像。</div>}
            </div>
            <div className="team-pane">
              <div className="result-meta table-title">战术序列频率 / 每 100 回合</div>
              <div className="comparison-scroll"><table className="comparison-table"><thead><tr><th>TEAM</th><th>SAMPLE</th>{TACTIC_COLUMNS.map(([key, label]) => <th key={key}>{label}</th>)}</tr></thead><tbody>{teamComparison.map((team) => <tr key={team.team}><td><strong>{team.team}</strong></td><td>{team.sample_size.matches}M · {team.sample_size.maps} maps<br /><small>{team.sample_size.rounds} rounds</small></td>{TACTIC_COLUMNS.map(([key]) => <td key={key}>{Number(team.labels[key]?.per_100_rounds || 0).toFixed(1)}</td>)}</tr>)}</tbody></table></div>
              <p className="method-note">基于事件事实和确定性 silver labels；爆弹候选为弱监督标签。用于描述样本，不直接推断战术因果。</p>
            </div>
              {comparisonLoading && <p role="status">正在读取双方样本…</p>}
              {comparisonError && <p role="alert">对比加载失败：{comparisonError}</p>}
              {playerComparison?.players?.length === 2 && <PlayerComparison comparison={playerComparison} />}
            {playerProfile?.brief && <div className="player-summary"><CoachBrief brief={playerProfile.brief} onSource={handleRoundSource} loading={roundLoading} /></div>}
            {playerProfile && <PlayerBehavior key={selectedPlayerId} profile={playerProfile} onSource={handleRoundSource} loading={roundLoading} />}
            <TacticalDrilldown profile={tacticProfile} map={tacticMap} side={tacticSide} opponent={tacticOpponent} onMap={setTacticMap} onSide={setTacticSide} onOpponent={setTacticOpponent} />
          </div>
        </section>

        <section className="evidence-card card"><div className="section-heading"><div><p className="eyebrow">06 / SOURCES</p><h2>证据引用</h2></div><span className="mono">{evidenceItems.length} HITS</span></div><div className="evidence-list">{evidenceItems.map((item, index) => <article key={item.source_id || index}><span className="evidence-id">{item.citation}</span><div><div className="result-meta">{item.metadata?.evidence_scope === "current_match" ? "当前 Demo" : "历史对照"} · {item.metadata?.tactic_type} · {item.metadata?.map} · R{item.metadata?.round_number || "—"}</div><p>{item.content}</p></div></article>)}{!evidenceItems.length && <div className="empty-search">完成一次分析后，这里会分开列出当前 Demo 与历史 GraphRAG 证据。</div>}</div></section>
      </main>
      {error && <button className="error-toast" onClick={() => setError("")}>{error} ×</button>}
    </div>
  );
}

function ReportVerification({ verification }) {
  const labels = { mode_review: "专属条目与对照分母", source_metrics: "输入事件与指标", source_evidence: "当前引用与来源", analyst_report: "Analyst 报告", coach_report: "Coach 报告", source_input: "输入完整性", coach_priorities: "训练主题范围" };
  return <section className="verification-card card" aria-label="报告核验详情">
    <div className="section-heading"><div><p className="eyebrow">REPORT / VERIFICATION</p><h2>报告核验详情</h2></div><span className="chip">{verification?.checks ? "来源一致性" : "旧版引用检查"}</span></div>
    {verification?.checks ? <>
      {verification.input_quality && <p className="question-note">
        已核对事件时间范围 {verification.input_quality.checked_rounds} / {verification.input_quality.total_rounds} 回合
        {" · "}历史检索{({available: "有候选", no_match: "无匹配", unavailable: "不可用"})[verification.historical_availability] || "状态未知"}
        {verification.input_quality.uncertain_rounds.length > 0 && " · 时间不明 R" + verification.input_quality.uncertain_rounds.join("、R")}
        {verification.input_quality.conflicting_rounds.length > 0 && " · 时间冲突 R" + verification.input_quality.conflicting_rounds.join("、R")}
      </p>}
      <div className="verification-checks">{verification.checks.map(check => <details key={check.id} data-check={check.id} data-status={check.status}>
        <summary>{check.status === "pass" ? "✓" : "!"} {labels[check.id] || check.id} · {check.status === "pass" ? "通过" : "需复核"}{check.checked_count != null && ` · ${check.checked_count} 项`}</summary>
        {check.reason && <p>{check.reason}</p>}{check.mismatch_count > 0 && <p>{check.mismatch_count} 处不一致</p>}
        {check.mismatches?.map((item, index) => <p key={index}>{item.path}：{item.reason}</p>)}
      </details>)}</div><p className="question-note">{verification.limitations?.join(" ")}</p>
    </> : <p className="question-note">此历史报告使用旧版核验，仅检查引用格式与部分缺失情况；尚未接受新版事实一致性核验。</p>}
  </section>;
}

function AnalysisQuestions({ taskId, analysis, payloadSha256 }) {
  const [kind, setKind] = useState("opening_losses");
  const [roundNumber, setRoundNumber] = useState(String(analysis.metrics?.round_summaries?.[0]?.round_number || 1));
  const [player, setPlayer] = useState("");
  const [answer, setAnswer] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  useEffect(() => { setAnswer(null); setError(""); }, [kind, roundNumber, player]);
  async function submit(event) {
    event.preventDefault();
    setBusy(true); setError(""); setAnswer(null);
    try { setAnswer(await askAnalysis(taskId, kind, kind === "round" ? roundNumber : player, { expectedPayloadSha256: payloadSha256 })); }
    catch (reason) { setError(reason.message); }
    finally { setBusy(false); }
  }
  return <section className="questions-card card" aria-label="当前比赛追问">
    <div className="section-heading"><div><p className="eyebrow">SAVED MATCH / FOLLOW-UP</p><h2>当前比赛追问</h2></div><span className="chip">只读 · 无模型调用</span></div>
    <p className="question-note">从已保存的比赛事件回答以下问题，附带回合来源。每次最多两步查询；不覆盖历史画像或战术因果推断。</p>
    <form className="question-form" onSubmit={submit}>
      <label>问题<select aria-label="追问类型" disabled={busy} value={kind} onChange={event => setKind(event.target.value)}>
        <option value="opening_losses">哪些回合拿到首杀后仍失利？</option><option value="post_plant_losses">哪些回合下包后仍失利？</option>
        <option value="round">指定回合发生了什么？</option><option value="player">选手本场交战数据如何？</option>
      </select></label>
      {kind === "round" && <label>回合编号<input aria-label="追问回合" required type="number" min="1" disabled={busy} value={roundNumber} onChange={event => setRoundNumber(event.target.value)} /></label>}
      {kind === "player" && <label>选手名称<input aria-label="追问选手" required maxLength="100" list="current-match-players" disabled={busy} value={player} onChange={event => setPlayer(event.target.value)} /><datalist id="current-match-players">{Object.keys(analysis.metrics?.players || {}).map(name => <option key={name} value={name} />)}</datalist></label>}
      <button className="primary-button" disabled={busy}>{busy ? "核查中…" : "查看证据"}</button>
    </form>
    {error && <p role="alert" className="question-error">{error}</p>}
    {answer && <div className="question-answer" role="status" data-status={answer.status}>
      <b>{ { found: "已找到证据", not_found: "记录范围内未找到", unknown: "信息不足", budget_exhausted: "达到步骤上限" }[answer.status] }</b>
      <p>{answer.answer}</p>
      {answer.kind === "player" && answer.facts.map(fact => <p key={fact.player}>来源覆盖 {answer.matched_rounds} 个包含该选手交战事件的回合。</p>)}
      <div className="question-sources">{answer.sources.map(source => <QuestionSource
        key={`${taskId}:${answer.provenance.payload_sha256}:${source.source_id}`} taskId={taskId}
        source={source} payloadSha256={answer.provenance.payload_sha256} />)}</div>
      <details className="question-provenance"><summary>查询范围与记录版本</summary>
        <p>{answer.provenance.map_name} · {answer.provenance.match_id}</p>
        <p>步骤 {answer.budget.steps_used}/{answer.budget.max_steps} · 模型调用 {answer.budget.model_calls}</p>
        <p>输入 SHA256：{answer.provenance.payload_sha256}</p><p>原分析版本：{answer.provenance.code_commit}</p>
      </details>
    </div>}
  </section>;
}

function QuestionSource({ taskId, source, payloadSha256 }) {
  const [open, setOpen] = useState(false);
  const [content, setContent] = useState(source.content ?? null);
  const [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    if (!open || content !== null) return;
    const controller = new AbortController();
    setError("");
    askAnalysis(taskId, "round", source.metadata.round_number, {
      detail: "full", expectedPayloadSha256: payloadSha256, signal: controller.signal,
    }).then(result => {
      if (controller.signal.aborted) return;
      const detail = result.sources?.[0];
      if (result.task_id !== taskId || result.provenance?.payload_sha256 !== payloadSha256
          || result.status !== "found" || result.sources.length !== 1
          || detail?.source_id !== source.source_id || detail?.citation !== source.citation
          || typeof detail?.content !== "string") throw new Error("来源与当前回答不一致，请重新查询。");
      setContent(detail.content);
    }).catch(reason => { if (!controller.signal.aborted) setError(reason.message); });
    return () => controller.abort();
  }, [open, content, attempt, taskId, payloadSha256, source.source_id, source.citation, source.metadata.round_number]);
  return <details onToggle={event => setOpen(event.currentTarget.open)}>
    <summary>[{source.citation}] · R{source.metadata.round_number} · 查看回合证据</summary>
    {open && (content !== null ? <p>{content}</p> : error ? <div className="question-error" role="alert"><p>{error}</p><button type="button" onClick={() => setAttempt(value => value + 1)}>重试读取</button></div> : <p role="status">正在读取本回合证据…</p>)}
    <small>{source.source_id}</small>
  </details>;
}

function ExecutionTimeline({ task }) {
  const events = task?.events || task?.result?.analysis?.execution_trace || [];
  const latest = Object.fromEntries(events.map(event => [event.node, event]));
  const labels = { started: "执行中", completed: "已完成", failed: "失败" };
  return <section className="flow-card card">
    <div className="section-heading"><div><p className="eyebrow">02 / ORCHESTRATION</p><h2>真实执行时间线</h2></div><span className="mono">{task?.status || "IDLE"}</span></div>
    <div className="flow-track">{FLOW.map((name, index) => {
      const event = latest[name];
      return <div className={`flow-step ${event?.status || ""}`} key={name} data-node={name} data-status={event?.status || "unrecorded"}>
        <span>{String(index + 1).padStart(2, "0")}</span><b>{name === "Retrieve" ? "Milvus + Graph" : name}</b>
        <small>{event ? labels[event.status] : "暂无事件"}{event?.duration_ms != null && ` · ${event.duration_ms} ms`}{event?.attempt > 1 && ` · 第 ${event.attempt} 次`}</small>
      </div>;
    })}</div>
    {task && !events.length && <p className="run-note">尚无节点记录；旧任务不会补造执行进度。</p>}
    {task?.status === "STARTED" && <p className="run-note">显示最近一次已保存事件，不代表 Worker 仍在线。中断后保留记录，不自动重跑模型。</p>}
    {task?.error && <p className="run-note">任务错误：{task.error}</p>}
    {task?.storage === "local" && <p className="run-note">本地持久记录 · 更新于 {new Date(task.updated_at * 1000).toLocaleString()} · 代码 {task.code_commit?.slice(0, 7)}</p>}
    {events.length > 0 && <details className="run-events"><summary>查看全部 {events.length} 条事件</summary>{events.map((event, index) => <div key={index}>
      <b>{event.node} · {labels[event.status]} · 第 {event.attempt} 次</b>
      <span>{new Date(event.at * 1000).toLocaleTimeString()}{event.duration_ms != null && ` · ${event.duration_ms} ms`}</span>
      {event.error_type && <span>{event.error_type}</span>}
      {event.details?.evidence_count != null && <span>检索证据 {event.details.evidence_count} 条</span>}
      {event.details?.selection_source && <span>{event.details.selection_source === "qwen_tool_call" ? "模型选择" : "规则建议"} · tokens {event.details.usage?.total_tokens ?? "—"}</span>}
      {event.details?.verification_status && <span>引用校验：{event.details.verification_status}</span>}
    </div>)}</details>}
  </section>;
}

function Metric({ label, value, suffix = "", accent = false, text = false }) { return <article className={`metric ${accent ? "accent" : ""}`}><span>{label}</span><strong className={text ? "metric-text" : ""}>{text ? value : formatNumber(value)}<small>{text ? "" : suffix}</small></strong></article>; }

function ReportBlock({ title, text, empty }) { return <article className="report-block"><div className="block-label">{title}</div><div className="report-text">{text || <span className="placeholder">{empty}</span>}</div></article>; }

function CoachBrief({ brief, onSource, loading }) { return <article className="coach-brief"><div className="brief-head"><div><div className="result-meta">DETERMINISTIC COACH BRIEF</div><h3>{brief.title}</h3></div><span className="chip">{brief.kind?.startsWith("player_") ? "样本说明" : "样本可信度"} · {brief.sample_confidence}</span></div><p className="brief-summary">{brief.summary}</p><div className="brief-section"><b>数据判读</b>{brief.findings.map((item) => <p key={item}>{item}</p>)}</div><div className="brief-section action"><b>{brief.kind?.startsWith("player_") ? "复盘核查" : "训练重点"}</b>{brief.actions.map((item) => <p key={item}>{item}</p>)}</div><p className="brief-caveat">{brief.caveat}</p>{brief.sources.length > 0 && <div className="brief-sources">{brief.sources.map((item) => <button key={item.id} disabled={loading} onClick={() => onSource(item.round_id, item.team)}>[{item.id}] · {item.player ? `${item.player} · ` : ""}{ROUND_OUTCOME_LABELS[item.outcome]} · {item.round_id}</button>)}</div>}<KeyRoundFilter key={`${brief.title}:${brief.focus_metric?.key || "all"}`} groups={brief.round_groups || []} focusKey={brief.focus_metric?.key} showTeam={brief.kind?.endsWith("comparison")} onSource={onSource} loading={loading} /></article>; }

function KeyRoundFilter({ groups, focusKey, showTeam, onSource, loading }) {
  const initialMetric = groups.some((group) => group.key === focusKey) ? focusKey : "all";
  const [metric, setMetric] = useState(initialMetric);
  const [outcome, setOutcome] = useState("all");
  const group = groups.find((item) => item.key === metric) || groups[0];
  const examples = (group?.examples || []).filter((item) => outcome === "all" || item.outcome === outcome);
  if (!group) return null;
  return <div className="key-round-filter"><div className="result-meta">KEY ROUND SAMPLES</div><div className="key-round-controls"><select aria-label="战术类型" value={metric} onChange={(event) => setMetric(event.target.value)}>{groups.map((item) => <option key={item.key} value={item.key}>{item.label} · {item.total}</option>)}</select><select aria-label="回合结果" value={outcome} onChange={(event) => setOutcome(event.target.value)}><option value="all">全部结果</option><option value="lost">失利</option><option value="won">获胜</option><option value="unknown">未知</option></select></div><div className="key-round-list">{examples.map((item) => <button key={`${item.player || item.team}:${item.source_id}`} disabled={loading} onClick={() => onSource(item.source_id, item.team)}><b>{ROUND_OUTCOME_LABELS[item.outcome]}</b>{showTeam && <span>{item.player || item.team}</span>}<span>{item.map} · R{item.round_number}</span><small>{item.match_id}</small></button>)}{!examples.length && <p>当前筛选没有可展示的回合样本。</p>}</div><p className="brief-caveat">{showTeam ? "每位对象每类" : "每类"}最多展示 12 个胜负交错样本；统计值仍使用该条件下的全部回合。</p></div>;
}

function RoundEvidence({ detail, comparison, onSource, loading, onClose }) { return <article className="round-evidence" id="round-evidence" tabIndex={-1}><div className="brief-head"><div><div className="result-meta">ROUND EVIDENCE</div><h3>{detail.map} · Round {detail.round_number}</h3></div><button className="round-close" onClick={onClose}>关闭</button></div><div className="round-outcome"><span>{detail.teams.join(" vs ")}</span><b>胜方 {detail.winner || "—"}</b><small>{ROUND_REASON_LABELS[detail.reason] || detail.reason || "未知结束原因"}</small></div><div className="round-counts">{Object.entries(detail.counts).map(([kind, count]) => <span key={kind}>{ROUND_KIND_LABELS[kind] || kind} · {count}</span>)}</div>{comparison && <RoundContrast comparison={comparison} onSource={onSource} loading={loading} />}<div className="round-timeline">{detail.timeline.map((item) => <div key={item.id} className={`timeline-${item.kind}`}><time>{item.tick == null ? "—" : item.tick}</time><i /><p>{item.label}</p></div>)}</div><div className="brief-caveat">来源：{detail.source_id} · 时间单位为 Demo tick；战术标签与原始事件并列展示。</div></article>; }

function RoundContrast({ comparison, onSource, loading }) {
  const selected = comparison.selected;
  return <div className="round-contrast"><div className="result-meta">SIMILAR ROUND CONTRAST · {comparison.team} · {selected.side}</div><div className="contrast-grid"><div className="contrast-selected"><b>当前 · {ROUND_OUTCOME_LABELS[selected.outcome]}</b><span>{selected.labels.map((item) => ROUND_TACTIC_LABELS[item] || item).join(" · ") || "无战术标签"}</span><small>{selected.sites.length ? `${selected.sites.join("/")} 点 · ` : ""}{selected.signals.kills || 0} 击杀 · {selected.signals.utility || 0} 道具</small></div>{comparison.contrasts.map((item) => <button key={item.source_id} disabled={loading} onClick={() => onSource(item.source_id, comparison.team)} aria-label={`查看相似回合 ${item.map} 第 ${item.round_number} 回合`}><b>对照 · {ROUND_OUTCOME_LABELS[item.outcome]} · {item.similarity_pct}%</b><span>{item.shared_labels.map((label) => ROUND_TACTIC_LABELS[label] || label).join(" · ") || "同地图同阵营"}</span><small>{item.observed_differences.join(" · ") || "观测指标接近"}</small><small>{item.match_id} · R{item.round_number}</small></button>)}</div>{!comparison.contrasts.length && <p className="brief-caveat">当前数据中没有同地图、同阵营且相反结果的可比回合。</p>}<p className="brief-caveat">差异只描述击杀、死亡、道具、补枪响应和包点；相似度按战术标签与包点集合计算，不代表战术因果。</p></div>;
}

function PlayerSampleQuality({ profile }) {
  const quality = profile.data_quality;
  if (!quality) return null;
  return <div className="brief-caveat">{quality.status === "no_sample" ? "当前筛选没有参赛样本，— 表示不可计算。" : <>回合分母：{quality.confirmed_rounds} 个名单确认，{quality.estimated_rounds} 个估算。{quality.estimated_rounds > 0 && "估算部分不保证覆盖替补变化。"}</>}<br />所属队伍按各场记录识别；指标描述已收录比赛，不代表长期水平。{profile.sample_scope && <details><summary>样本比赛与统计口径</summary><p>比赛 ID：{profile.sample_scope.match_ids.join("、") || "无"}。比赛日期尚未收录。</p><p>K/D = 击杀 ÷ 死亡；首杀成功率 = 首杀 ÷（首杀 + 首死）；每百回合指标 = 次数 ÷ 参赛回合 × 100。分母为零时不可计算。</p></details>}</div>;
}

function PlayerProfile({ profile, onSource, loading }) {
  const combat = profile.combat || {};
  const rates = profile.rates_per_100_rounds || {};
  const examples = profile.round_groups?.flatMap((group) => group.examples.slice(0, 2)) || [];
  return <div className="player-profile"><div className="player-title"><div><strong>{profile.name}</strong><span>{profile.team}</span></div><small>{profile.sample_size.matches} matches · {profile.sample_size.maps} maps · {profile.sample_size.rounds} rounds</small></div><PlayerSampleQuality profile={profile} /><div className="profile-metrics"><ProfileMetric label="K/D" value={combat.kd_ratio ?? "—"} /><ProfileMetric label="OPENING WIN" value={combat.opening_duel_win_pct == null ? "—" : `${combat.opening_duel_win_pct}%`} /><ProfileMetric label="KILLS / 100R" value={rates.kills} /><ProfileMetric label="TRADES / 100R" value={rates.trade_kills} /></div><div className="tactic-chips">{TACTIC_COLUMNS.map(([key, label]) => <span key={key}>{label}<b>{profile.tactical_participation?.[key] || 0}</b></span>)}</div><div className="player-rounds">{examples.slice(0, 6).map((item, index) => <button key={`${item.source_id}:${index}`} disabled={loading} onClick={() => onSource(item.source_id, item.team)}>{item.map} · R{item.round_number}</button>)}</div><div className="source-hint">SOURCE · {profile.source_round_ids?.[0] || "unavailable"}</div></div>;
}

function PlayerBehavior({ profile, onSource, loading }) {
  const [behaviorKey, setBehaviorKey] = useState("opening_kills");
  const [outcome, setOutcome] = useState("all");
  const behavior = profile.behavior_outcomes;
  if (!behavior) return null;
  const group = behavior.groups.find((item) => item.key === behaviorKey) || behavior.groups[0];
  const baseline = behavior.baseline;
  return <div className="player-behavior">
    <div className="section-heading"><div><p className="eyebrow">PLAYER BEHAVIOR / ROUND OUTCOME</p><h3>{profile.name} · 个体行为与回合结果</h3></div>
      <span className="chip">描述性关联</span></div>
    <p className="comparison-note">当前范围：{profile.filters.map || "全部地图"} / {profile.filters.side || "T + CT"} / {profile.filters.opponent || "全部对手"}。基线 {baseline.rounds} 回合，{baseline.wins} 胜 / {baseline.losses} 负 / {baseline.unknown} 未知；回合胜率 {formatPercent(baseline.round_win_pct)}。</p>
    <div className="behavior-controls"><label>个体行为<select value={behaviorKey} onChange={(event) => setBehaviorKey(event.target.value)}>{behavior.groups.map((item) => <option key={item.key} value={item.key}>{item.label}</option>)}</select></label>
      <label>引用回合结果<select value={outcome} onChange={(event) => setOutcome(event.target.value)}><option value="all">全部结果</option><option value="won">胜</option><option value="lost">负</option><option value="unknown">未知</option></select></label></div>
    <div className="behavior-grid">{[["observed", "观测到该行为"], ["not_observed", "未观测到该行为"]].map(([key, label]) => {
      const bucket = group[key];
      const examples = bucket.examples.filter((item) => outcome === "all" || item.outcome === outcome);
      return <section key={key}><b>{label}</b><strong>{formatPercent(bucket.round_win_pct)} <small>回合胜率</small></strong>
        <p>{bucket.rounds} 回合 · {bucket.wins} 胜 / {bucket.losses} 负 / {bucket.unknown} 未知</p>
        <p>胜率分母：{bucket.decided_rounds} 个结果已知的回合</p>
        <div className="player-rounds">{examples.map((item) => <button key={item.source_id} disabled={loading} onClick={() => onSource(item.source_id, item.team)} aria-label={`查看${label}的${ROUND_OUTCOME_LABELS[item.outcome]}回合 ${item.match_id} ${item.map} R${item.round_number}`}>{ROUND_OUTCOME_LABELS[item.outcome]} · {item.match_id} · {item.map} R{item.round_number}</button>)}</div>
        {!examples.length && <p>此组没有符合所选结果的引用回合。</p>}
      </section>;
    })}</div>
    <p className="comparison-note">两组胜率差：{group.win_rate_difference_pp == null ? "—（至少一组无法计算）" : `${group.win_rate_difference_pp > 0 ? "+" : ""}${group.win_rate_difference_pp.toFixed(2)} 个百分点`}。引用按固定顺序列出每种结果最多 3 回合，不是随机样本；点击后在上方回合时间线核查。</p>
    <p className="brief-caveat">{behavior.caveat}</p>
  </div>;
}

function PlayerComparison({ comparison }) {
  const { players, sample_comparison: sample } = comparison;
  const filters = sample?.filters || {};
  return <div className="player-comparison">
    <div className="result-meta">选手对比 · 样本说明</div>
    <p className="comparison-note">共同筛选：{filters.map || "全部地图"} / {filters.side || "双方阵营"} / {filters.opponent || "全部对手"}</p>
    <div className="player-comparison-grid">{players.map((player, index) => <section key={player.player_id}>
      <b>{player.name}</b><span>{player.team}</span>
      <span>{player.sample_size.matches} 场 · {player.sample_size.maps} 图 · {player.sample_size.rounds} 回合</span>
      <span>K/D {player.combat.kd_ratio ?? "—"}（{player.combat.kills} 杀 / {player.combat.deaths} 死）</span>
      <span>首杀 {formatPercent(player.combat.opening_duel_win_pct)}（{player.combat.opening_kills} / {player.combat.opening_kills + player.combat.opening_deaths} 次机会）</span>
      <span>击杀/100R {player.rates_per_100_rounds.kills ?? "—"}</span>
      <span>补枪/100R {player.rates_per_100_rounds.trade_kills ?? "—"}</span>
      <span>共同条件覆盖 {formatPercent(sample?.common_condition_coverage?.[index]?.pct)}</span>
      <PlayerSampleQuality profile={player} />
      <details className="comparison-composition"><summary>地图 / 阵营 / 对手组成</summary>
        {player.sample_scope.composition.length ? player.sample_scope.composition.map((row) => <p className="comparison-note" key={JSON.stringify([row.map, row.side, row.opponents])}>{row.map} · {row.side} · {row.opponents.join(" / ") || "对手未知"}：{row.rounds} 回合</p>) : <p>无参赛样本</p>}
      </details>
    </section>)}</div>
    {sample && <><p className="comparison-note">共同比赛 {sample.shared_match_ids.length} 场 · 共同参赛 {sample.shared_participation_rounds} 回合 · 共同条件 {sample.shared_condition_count} 组</p>
      <p className="comparison-note">共同条件指双方均有样本的地图、阵营、对手组合；覆盖率不表示已匹配或重加权。</p>
      <ul className="comparison-notes">{sample.warnings.map((warning) => <li key={warning}>{warning}</li>)}</ul></>}
  </div>;
}

function ProfileMetric({ label, value }) { return <div><span>{label}</span><strong>{value ?? "—"}</strong></div>; }

function TacticalDrilldown({ profile, map, side, opponent, onMap, onSide, onOpponent }) {
  if (!profile) return <div className="tactic-drilldown empty-search">等待战术切片数据。</div>;
  const conversions = profile.conversions || {};
  const leader = (key) => profile.role_leaders?.[key]?.[0];
  return <div className="tactic-drilldown"><div className="drilldown-head"><div><div className="result-meta">CONTEXTUAL TACTICAL SLICE</div><h3>{profile.team} · {map || "ALL MAPS"} · {side || "BOTH SIDES"}</h3></div><small>{profile.sample_size.matches} matches · {profile.sample_size.maps} maps · {profile.sample_size.rounds} rounds</small></div><div className="drilldown-filters"><select value={map} onChange={(event) => onMap(event.target.value)}><option value="">全部地图</option>{profile.available_filters.maps.map((item) => <option key={item}>{item}</option>)}</select><select value={side} onChange={(event) => onSide(event.target.value)}><option value="">T + CT</option><option value="T">T</option><option value="CT">CT</option></select><select value={opponent} onChange={(event) => onOpponent(event.target.value)}><option value="">全部对手</option>{profile.available_filters.opponents.map((item) => <option key={item}>{item}</option>)}</select></div><div className="conversion-grid"><ConversionMetric label="ROUND WIN" value={profile.outcomes.round_win_pct} count={profile.sample_size.decided_rounds} /><ConversionMetric label="OPENING → WIN" {...conversionProps(conversions.opening_won)} /><ConversionMetric label="OPENING LOSS → WIN" {...conversionProps(conversions.opening_lost_recovery)} /><ConversionMetric label="TRADE ROUND" {...conversionProps(conversions.trade_round)} /><ConversionMetric label="POST-PLANT" {...conversionProps(conversions.post_plant)} /><ConversionMetric label="RETAKE CONTACT" {...conversionProps(conversions.retake_contact)} /><ConversionMetric label="EXECUTE CANDIDATE" {...conversionProps(conversions.execute_candidate)} /></div><div className="role-strip"><RoleLeader label="OPENING" leader={leader("opening_kills")} /><RoleLeader label="TRADE" leader={leader("trade_kills")} /><RoleLeader label="UTILITY" leader={leader("utility_burst_participation")} />{profile.site_breakdown.map((item) => <div key={item.site}><span>SITE {item.site}</span><strong>{formatPercent(item.round_win_pct)}</strong><small>{item.rounds} tagged rounds</small></div>)}</div><div className="source-hint">SOURCE · {profile.source_round_ids?.[0] || "no rounds for this slice"}</div></div>;
}

function conversionProps(value = {}) { return { value: value.round_win_pct, count: value.opportunities }; }
function formatPercent(value) { return value == null ? "—" : `${Number(value).toFixed(1)}%`; }
function ConversionMetric({ label, value, count }) { return <div><span>{label}</span><strong>{formatPercent(value)}</strong><small>{count || 0} opportunities</small></div>; }
function RoleLeader({ label, leader }) { return <div><span>{label} LEADER</span><strong>{leader?.name || "—"}</strong><small>{leader ? `${leader.count} · ${formatPercent(leader.share_pct)}` : "no observation"}</small></div>; }

function GraphCanvas({ positions, edges }) {
  const nodes = Object.values(positions);
  const height = Math.max(320, ...nodes.map(({ y }) => y + 38));
  return <div className="graph-canvas"><div className="graph-scroll" role="region" aria-label="可滚动的战术关系图" tabIndex={0}><svg viewBox={`0 0 900 ${height}`} role="img" aria-label="CS2 tactical graph"><g className="edges">{edges.map((edge, index) => { const from = positions[edge.source]; const to = positions[edge.target]; return from && to ? <line key={index} x1={from.x} y1={from.y} x2={to.x} y2={to.y} /> : null; })}</g><g>{nodes.map(({ x, y, node }) => <g className={`graph-node node-${node.type}`} key={node.id} transform={`translate(${x}, ${y})`}><circle r="17" /><text x="25" y="4">{node.label?.slice(0, 24)}</text><title>{node.id}</title></g>)}</g></svg></div><div className="legend"><span><i className="legend-match" />match/map</span><span><i className="legend-round" />round</span><span><i className="legend-tactic" />tactical sequence</span><span><i className="legend-event" />event</span></div></div>;
}

createRoot(document.getElementById("root")).render(<App />);
