async function request(path, options = {}) {
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.detail || data.error || `Request failed: ${response.status}`);
  }
  return data;
}

export function uploadDemo(file, analysisMode) {
  const body = new FormData();
  body.append("file", file);
  body.append("analysis_mode", analysisMode);
  return request("/api/upload-demo", { method: "POST", body });
}

export function getAnalysisRuns() {
  return request("/api/tasks");
}

export function cancelUnclaimed(id) {
  return request(`/api/tasks/${encodeURIComponent(id)}/cancel`, { method: "POST" });
}

export function retryAnalysis(id) {
  return request(`/api/tasks/${encodeURIComponent(id)}/retry`, { method: "POST" });
}

export function getTask(taskId, signal) {
  return request(`/api/tasks/${encodeURIComponent(taskId)}`, { signal });
}

export async function getOpenings(taskId, team, signal) {
  const query = team ? "?" + new URLSearchParams({ team }) : "";
  const response = await fetch(`/api/tasks/${encodeURIComponent(taskId)}/ct-openings${query}`, { signal });
  if (response.status === 404 && !team) return null;
  if (!response.ok) throw new Error("Opening records unavailable");
  return response.json();
}

export function askAnalysis(taskId, kind, value, { detail = kind === 'round' ? 'full' : 'compact', expectedPayloadSha256, signal } = {}) {
  const params = new URLSearchParams({ kind, detail });
  if (kind === 'round') params.set('round_number', value);
  if (kind === 'player') params.set('player', value);
  if (expectedPayloadSha256) params.set('expected_payload_sha256', expectedPayloadSha256);
  return request(`/api/tasks/${encodeURIComponent(taskId)}/questions?${params}`, { signal });
}

export function getLlmStatus() {
  return request("/api/settings/llm");
}

export function getLlmBudget() {
  return request("/api/settings/llm/budget");
}

export function saveLlmKey(apiKey) {
  return request("/api/settings/llm/key", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ api_key: apiKey }),
  });
}

export function getGraphMaps() {
  return request("/api/graph/maps");
}

export function getGraphStats() {
  return request("/api/graph/stats");
}

export function getGraphPlayers(team, limit = 10) {
  const params = new URLSearchParams({ limit: String(limit) });
  if (team) params.set("team", team);
  return request(`/api/graph/players?${params}`);
}

export function getPlayerProfile(playerId, filters = {}) {
  const params = new URLSearchParams();
  if (filters.mapName) params.set("map_name", filters.mapName);
  if (filters.side) params.set("side", filters.side);
  if (filters.opponent) params.set("opponent", filters.opponent);
  const query = params.size ? `?${params}` : "";
  return request(`/api/graph/players/${encodeURIComponent(playerId)}${query}`);
}

export function compareGraphPlayers(players, filters = {}) {
  const params = new URLSearchParams({ players: players.join(",") });
  if (filters.mapName) params.set("map_name", filters.mapName);
  if (filters.side) params.set("side", filters.side);
  if (filters.opponent) params.set("opponent", filters.opponent);
  return request(`/api/graph/players/compare?${params}`);
}

export function compareGraphTeams(teams) {
  const params = new URLSearchParams({ teams: teams.join(",") });
  return request(`/api/graph/teams/compare?${params}`);
}

export function getTeamTactics(team, filters = {}) {
  const params = new URLSearchParams();
  if (filters.mapName) params.set("map_name", filters.mapName);
  if (filters.side) params.set("side", filters.side);
  if (filters.opponent) params.set("opponent", filters.opponent);
  const query = params.size ? `?${params}` : "";
  return request(`/api/graph/teams/${encodeURIComponent(team)}/tactics${query}`);
}

export function getSubgraph(mapName) {
  const query = mapName ? `?map_name=${encodeURIComponent(mapName)}` : "";
  return request(`/api/graph/subgraph${query}`);
}

export function searchGraph(query, mapName) {
  const params = new URLSearchParams({ q: query, limit: "6" });
  if (mapName) params.set("map_name", mapName);
  return request(`/api/graph/search?${params}`);
}

export function getGraphRound(sourceId, team) {
  const params = new URLSearchParams({ source_id: sourceId });
  if (team) params.set("team", team);
  return request(`/api/graph/round?${params}`);
}
