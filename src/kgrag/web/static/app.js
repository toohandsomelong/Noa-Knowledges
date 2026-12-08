const STORAGE_KEY = "noa-kgrag-settings";

const DEFAULT_SETTINGS = {
  theme: "light",
  fontSize: "medium",
  autoScroll: true,
  showSources: true,
  topKNodes: 5,
  topKWalks: 5,
  maxContextTokens: 4096,
  minScore: 0,
  useCache: true,
  verbalized: true,
  walkType: "bfs",
  temperature: 0,
  seed: null,
  maxOutputTokens: 512,
};

const FONT_SIZE_PX = {
  small: 14,
  medium: 16,
  large: 18,
};

const messages = document.getElementById("messages");
const composer = document.getElementById("composer");
const input = document.getElementById("input");
const status = document.getElementById("status");
const statusText = document.getElementById("status-text");
const headerCounter = document.getElementById("header-counter");
const navChat = document.getElementById("nav-chat");
const navSettings = document.getElementById("nav-settings");
const navGraph = document.getElementById("nav-graph");
const chatView = document.getElementById("chat-view");
const settingsView = document.getElementById("settings-view");
const graphView = document.getElementById("graph-view");
const graphStats = document.getElementById("graph-stats");
const graphQuery = document.getElementById("graph-query");
const graphEmpty = document.getElementById("graph-empty");
const graphDetail = document.getElementById("graph-detail");
const graphFitBtn = document.getElementById("graph-fit");
const graphClearBtn = document.getElementById("graph-clear");
const cyContainer = document.getElementById("cy");

const themeToggle = document.getElementById("theme-toggle");
const fontSizeSelect = document.getElementById("font-size-select");
const autoScrollToggle = document.getElementById("auto-scroll-toggle");
const showSourcesToggle = document.getElementById("show-sources-toggle");
const topKNodesInput = document.getElementById("top-k-nodes");
const topKWalksInput = document.getElementById("top-k-walks");
const maxContextInput = document.getElementById("max-context");
const minScoreInput = document.getElementById("min-score");
const topKNodesValue = document.getElementById("top-k-nodes-value");
const topKWalksValue = document.getElementById("top-k-walks-value");
const maxContextValue = document.getElementById("max-context-value");
const minScoreValue = document.getElementById("min-score-value");
const verbalizedToggle = document.getElementById("verbalized-toggle");
const walkTypeSelect = document.getElementById("walk-type");
const useCacheToggle = document.getElementById("use-cache-toggle");
const temperatureInput = document.getElementById("temperature");
const seedInput = document.getElementById("seed");
const maxOutputTokensInput = document.getElementById("max-output-tokens");
const temperatureValue = document.getElementById("temperature-value");
const maxOutputTokensValue = document.getElementById("max-output-tokens-value");

const clearCacheBtn = document.getElementById("clear-cache");
const cacheStatus = document.getElementById("cache-status");
const reindexBtn = document.getElementById("reindex");
const reindexStatus = document.getElementById("reindex-status");
const resetSettingsBtn = document.getElementById("reset-settings");

let settings = loadSettings();
let isAsking = false;
let isApplying = false;
let messageCount = 0;
let cy = null;
let currentGraphResult = null;

function updateCounter() {
  headerCounter.textContent = String(messageCount).padStart(2, "0");
}

function escapeHtml(text) {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function loadSettings() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      return {...DEFAULT_SETTINGS, ...parsed};
    }
  } catch {
  }
  return {...DEFAULT_SETTINGS};
}

function saveSettings() {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(settings));
}

function formatMinScore(value) {
  const number = Number(value);
  return number > 0 ? number.toFixed(2) : "Off";
}

function applySettings() {
  isApplying = true;

  document.body.classList.toggle("dark", settings.theme === "dark");
  document.body.classList.toggle("hide-sources", !settings.showSources);
  document.documentElement.style.setProperty(
    "--bubble-font-size",
    `${FONT_SIZE_PX[settings.fontSize] || 16}px`
  );

  themeToggle.checked = settings.theme === "dark";
  fontSizeSelect.value = settings.fontSize;
  autoScrollToggle.checked = settings.autoScroll;
  showSourcesToggle.checked = settings.showSources;
  topKNodesInput.value = String(settings.topKNodes);
  topKWalksInput.value = String(settings.topKWalks);
  maxContextInput.value = String(settings.maxContextTokens);
  minScoreInput.value = String(settings.minScore);
  if (verbalizedToggle) {
    verbalizedToggle.checked = settings.verbalized;
  }
  if (walkTypeSelect) {
    walkTypeSelect.value = settings.walkType;
  }
  useCacheToggle.checked = settings.useCache;
  temperatureInput.value = String(settings.temperature);
  seedInput.value = settings.seed === null ? "" : String(settings.seed);
  maxOutputTokensInput.value = String(settings.maxOutputTokens);
  topKNodesValue.textContent = String(settings.topKNodes);
  topKWalksValue.textContent = String(settings.topKWalks);
  maxContextValue.textContent = String(settings.maxContextTokens);
  minScoreValue.textContent = formatMinScore(settings.minScore);
  temperatureValue.textContent = Number(settings.temperature).toFixed(2);
  maxOutputTokensValue.textContent = String(settings.maxOutputTokens);

  isApplying = false;
}

function updateSettingsFromUi() {
  if (isApplying) {
    return;
  }
  settings.theme = themeToggle.checked ? "dark" : "light";
  settings.fontSize = fontSizeSelect.value;
  settings.autoScroll = autoScrollToggle.checked;
  settings.showSources = showSourcesToggle.checked;
  settings.topKNodes = parseInt(topKNodesInput.value, 10);
  settings.topKWalks = parseInt(topKWalksInput.value, 10);
  settings.maxContextTokens = parseInt(maxContextInput.value, 10);
  settings.minScore = parseFloat(minScoreInput.value);
  if (verbalizedToggle) {
    settings.verbalized = verbalizedToggle.checked;
  }
  if (walkTypeSelect) {
    settings.walkType = walkTypeSelect.value;
  }
  settings.useCache = useCacheToggle.checked;
  settings.temperature = parseFloat(temperatureInput.value);
  const seedRaw = seedInput.value.trim();
  settings.seed = seedRaw === "" ? null : parseInt(seedRaw, 10);
  if (Number.isNaN(settings.seed)) {
    settings.seed = null;
  }
  settings.maxOutputTokens = parseInt(maxOutputTokensInput.value, 10);
  saveSettings();
  applySettings();
}

function resetSettings() {
  settings = {...DEFAULT_SETTINGS};
  saveSettings();
  applySettings();
}

async function clearCache() {
  if (!window.confirm("This deletes all saved answers. Continue?")) {
    return;
  }
  clearCacheBtn.disabled = true;
  cacheStatus.textContent = "";
  try {
    const response = await fetch("/api/cache/clear", {method: "POST"});
    const data = await response.json();
    if (!response.ok) {
      throw new Error("clear failed");
    }
    cacheStatus.textContent = `Cleared (${data.cleared})`;
    setTimeout(() => {
      cacheStatus.textContent = "";
    }, 3000);
  } catch {
    cacheStatus.textContent = "Failed";
  } finally {
    clearCacheBtn.disabled = false;
  }
}

async function reindex() {
  if (!window.confirm("Regenerate walks and FAISS index from the graph? This can take a few minutes.")) {
    return;
  }
  reindexBtn.disabled = true;
  reindexStatus.textContent = "Reindexing...";
  try {
    const response = await fetch("/api/reindex", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        walk_type: settings.walkType,
        index_mode: settings.verbalized ? "verbalized" : "raw",
      }),
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || "reindex failed");
    }
    const combo = `${data.walk_type} / ${data.index_mode}`;
    reindexStatus.textContent = data.empty
      ? `Built (empty) ${combo} (${data.nodes} nodes / ${data.walks} walks)`
      : `Done ${combo} (${data.nodes} nodes / ${data.walks} walks)`;
    setTimeout(() => {
      reindexStatus.textContent = "";
    }, 5000);
  } catch (error) {
    reindexStatus.textContent = error.message || "Failed";
  } finally {
    reindexBtn.disabled = false;
  }
}

function getAskPayload(question, reCache) {
  return {
    question,
    top_k_nodes: settings.topKNodes,
    top_k_walks_per_node: settings.topKWalks,
    max_context_tokens: settings.maxContextTokens,
    min_node_score: settings.minScore,
    use_cache: settings.useCache,
    re_cache: reCache,
    index_mode: settings.verbalized ? "verbalized" : "raw",
    walk_type: settings.walkType,
    temperature: settings.temperature,
    seed: settings.seed,
    max_output_tokens: settings.maxOutputTokens,
  };
}

function maybeScroll() {
  if (settings.autoScroll) {
    messages.scrollTop = messages.scrollHeight;
  }
}

function setGlobalLoading(loading) {
  input.disabled = loading;
  composer.querySelector(".send").disabled = loading;
}

function renderSources(result) {
  const nodeIds = result.node_ids || [];
  const walkIds = result.walk_ids || [];
  if (!nodeIds.length && !walkIds.length) {
    return "";
  }
  const nodes = nodeIds.map((id) => `<li>${escapeHtml(id)}</li>`).join("");
  const walks = walkIds.map((id) => `<li>${escapeHtml(id)}</li>`).join("");
  let html = '<details class="sources"><summary>';
  html += `Sources / ${nodeIds.length} nodes / ${walkIds.length} walks`;
  html += "</summary>";
  if (nodeIds.length) {
    html += `<div class="source-group">Nodes</div><ul>${nodes}</ul>`;
  }
  if (walkIds.length) {
    html += `<div class="source-group">Walks</div><ul>${walks}</ul>`;
  }
  html += "</details>";
  return html;
}

function appendBubble(role, html) {
  const bubble = document.createElement("div");
  bubble.className = `bubble ${role}`;
  bubble.innerHTML = html;
  messages.appendChild(bubble);
  maybeScroll();
  return bubble;
}

function appendUser(text) {
  appendBubble("user", escapeHtml(text));
}

function updateVersionNav(bubble) {
  const nav = bubble.querySelector(".version-nav");
  const total = bubble._versions.length;
  if (total <= 1) {
    nav.classList.add("hidden");
    return;
  }
  nav.classList.remove("hidden");
  nav.querySelector(".version-label").textContent = `${bubble._index + 1}/${total}`;
  nav.querySelector(".prev").disabled = bubble._index === 0;
  nav.querySelector(".next").disabled = bubble._index === total - 1;
}

function renderBubble(bubble) {
  const result = bubble._versions[bubble._index];
  const nodeCount = (result.node_ids || []).length;
  const walkCount = (result.walk_ids || []).length;
  bubble.classList.toggle("abstained", result.abstained);
  bubble.classList.toggle("error", false);
  bubble.querySelector(".bubble-tag").textContent = result.abstained ? "Abstained" : "Response";
  bubble.querySelector(".bubble-meta").textContent = `NODES ${nodeCount} / WALKS ${walkCount}`;
  bubble.querySelector(".answer").innerHTML = escapeHtml(result.answer).replace(/\n/g, "<br>");
  bubble.querySelector(".sources-container").innerHTML = renderSources(result);
  updateVersionNav(bubble);
  maybeScroll();
}

function setBubbleLoading(bubble, loading) {
  bubble.classList.toggle("loading", loading);
  bubble.querySelectorAll(".bubble-actions button").forEach((btn) => {
    btn.disabled = loading;
  });
  if (loading) {
    bubble.querySelector(".bubble-tag").textContent = "Answering";
    bubble.querySelector(".bubble-meta").textContent = "";
    bubble.querySelector(".answer").textContent = "Đang trả lời...";
    bubble.querySelector(".sources-container").innerHTML = "";
    updateVersionNav(bubble);
  }
}

function showBubbleError(bubble, text) {
  bubble.classList.add("error");
  bubble.querySelector(".bubble-tag").textContent = "Error";
  bubble.querySelector(".bubble-meta").textContent = "";
  bubble.querySelector(".answer").textContent = text;
  bubble.querySelector(".sources-container").innerHTML = "";
  updateVersionNav(bubble);
}

function createBotBubble(question, result) {
  const bubble = document.createElement("div");
  bubble.className = `bubble bot ${result.abstained ? "abstained" : ""}`;
  bubble.innerHTML = `
    <div class="bubble-head">
      <span class="bubble-tag">Response</span>
      <span class="bubble-meta"></span>
    </div>
    <div class="answer"></div>
    <div class="sources-container"></div>
    <div class="bubble-actions">
      <button class="action-btn regen" title="Regenerate" aria-label="Regenerate">
        <svg class="icon" aria-hidden="true"><use href="#icon-refresh"></use></svg>
      </button>
      <button class="action-btn graph" title="View graph" aria-label="View graph">
        <svg class="icon" aria-hidden="true"><use href="#icon-graph"></use></svg>
      </button>
      <div class="version-nav hidden">
        <button class="action-btn prev" title="Previous version" aria-label="Previous version">
          <svg class="icon" aria-hidden="true"><use href="#icon-chevron-left"></use></svg>
        </button>
        <span class="version-label">1/1</span>
        <button class="action-btn next" title="Next version" aria-label="Next version">
          <svg class="icon" aria-hidden="true"><use href="#icon-chevron-right"></use></svg>
        </button>
      </div>
    </div>
  `;
  bubble._question = question;
  bubble._versions = [result];
  bubble._index = 0;

  bubble.querySelector(".regen").addEventListener("click", () => {
    ask(question, bubble, true);
  });
  bubble.querySelector(".graph").addEventListener("click", () => {
    showGraphForBubble(bubble);
  });
  bubble.querySelector(".prev").addEventListener("click", () => {
    if (bubble._index > 0) {
      bubble._index -= 1;
      renderBubble(bubble);
    }
  });
  bubble.querySelector(".next").addEventListener("click", () => {
    if (bubble._index < bubble._versions.length - 1) {
      bubble._index += 1;
      renderBubble(bubble);
    }
  });

  messages.appendChild(bubble);
  renderBubble(bubble);
  maybeScroll();
  return bubble;
}

function parseSseFrame(frame) {
  let event = "message";
  const dataLines = [];
  for (const line of frame.split("\n")) {
    if (line.startsWith("event:")) {
      event = line.slice(6).trim();
    } else if (line.startsWith("data:")) {
      dataLines.push(line.slice(5).trimStart());
    }
  }
  if (!dataLines.length) {
    return null;
  }
  const raw = dataLines.join("\n");
  try {
    return {event, data: JSON.parse(raw)};
  } catch {
    return {event, data: raw};
  }
}

function applyAnswerResult(bubble, result, isNew) {
  if (isNew) {
    bubble._versions = [result];
    bubble._index = 0;
  } else {
    bubble._versions.push(result);
    bubble._index = bubble._versions.length - 1;
  }
  renderBubble(bubble);
}

async function streamAnswer(question, bubble, reCache) {
  const response = await fetch("/api/ask/stream", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(getAskPayload(question, reCache)),
  });
  if (!response.ok || !response.body) {
    const data = await response.json().catch(() => ({}));
    throw new Error(data.error || `Lỗi ${response.status}`);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let answer = "";
  let result = null;

  while (true) {
    const {value, done} = await reader.read();
    if (done) {
      break;
    }
    buffer += decoder.decode(value, {stream: true});
    let boundary = buffer.indexOf("\n\n");
    while (boundary !== -1) {
      const frame = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      const parsed = parseSseFrame(frame);
      if (parsed) {
        if (parsed.event === "token") {
          answer += parsed.data;
          bubble.classList.remove("loading");
          bubble.querySelector(".bubble-tag").textContent = "Response";
          bubble.querySelector(".answer").innerHTML = escapeHtml(answer).replace(/\n/g, "<br>");
          maybeScroll();
        } else if (parsed.event === "done") {
          result = parsed.data;
        } else if (parsed.event === "error") {
          throw new Error((parsed.data && parsed.data.error) || "stream failed");
        }
      }
      boundary = buffer.indexOf("\n\n");
    }
  }

  if (!result) {
    throw new Error("stream ended without result");
  }
  return result;
}

async function requestAnswer(question, reCache) {
  const response = await fetch("/api/ask", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(getAskPayload(question, reCache)),
  });
  const result = await response.json();
  if (!response.ok) {
    const text = result.code === "empty_index"
      ? `${result.error} Select the mode and click Reindex.`
      : (result.error || `Lỗi ${response.status}`);
    throw new Error(text);
  }
  return result;
}

async function ask(question, bubble = null, reCache = false) {
  if (isAsking) {
    return;
  }
  isAsking = true;

  const isNew = bubble === null;
  const target = bubble || createBotBubble(question, {
    answer: "",
    abstained: false,
    node_ids: [],
    walk_ids: [],
  });
  setBubbleLoading(target, true);
  setGlobalLoading(true);

  try {
    let result;
    try {
      result = await streamAnswer(question, target, reCache);
    } catch {
      result = await requestAnswer(question, reCache);
    }
    applyAnswerResult(target, result, isNew);
  } catch (error) {
    showBubbleError(target, error.message || "Không thể kết nối đến máy chủ.");
  } finally {
    isAsking = false;
    setBubbleLoading(target, false);
    setGlobalLoading(false);
    maybeScroll();
  }
}

composer.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = input.value.trim();
  if (!text || isAsking) {
    return;
  }
  appendUser(text);
  messageCount += 1;
  updateCounter();
  input.value = "";
  input.rows = 1;
  input.style.height = "auto";
  maybeScroll();
  ask(text);
});

input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    composer.requestSubmit();
  }
});

input.addEventListener("input", () => {
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 150)}px`;
});

themeToggle.addEventListener("change", updateSettingsFromUi);
fontSizeSelect.addEventListener("change", updateSettingsFromUi);
autoScrollToggle.addEventListener("change", updateSettingsFromUi);
showSourcesToggle.addEventListener("change", updateSettingsFromUi);
topKNodesInput.addEventListener("input", updateSettingsFromUi);
topKWalksInput.addEventListener("input", updateSettingsFromUi);
maxContextInput.addEventListener("input", updateSettingsFromUi);
minScoreInput.addEventListener("input", updateSettingsFromUi);
if (verbalizedToggle) {
  verbalizedToggle.addEventListener("change", updateSettingsFromUi);
}
if (walkTypeSelect) {
  walkTypeSelect.addEventListener("change", updateSettingsFromUi);
}
useCacheToggle.addEventListener("change", updateSettingsFromUi);
temperatureInput.addEventListener("input", updateSettingsFromUi);
seedInput.addEventListener("input", updateSettingsFromUi);
maxOutputTokensInput.addEventListener("input", updateSettingsFromUi);
clearCacheBtn.addEventListener("click", clearCache);
reindexBtn.addEventListener("click", reindex);
resetSettingsBtn.addEventListener("click", resetSettings);

function switchView(view) {
  chatView.classList.remove("active");
  settingsView.classList.remove("active");
  graphView.classList.remove("active");
  navChat.classList.remove("active");
  navSettings.classList.remove("active");
  navGraph.classList.remove("active");

  if (view === "settings") {
    settingsView.classList.add("active");
    navSettings.classList.add("active");
  } else if (view === "graph") {
    graphView.classList.add("active");
    navGraph.classList.add("active");
    if (cy) {
      cy.resize();
      cy.fit(cy.elements(), 48);
    }
  } else {
    chatView.classList.add("active");
    navChat.classList.add("active");
    input.focus();
  }
}

function onHashChange() {
  const hash = window.location.hash.replace("#", "");
  switchView(hash === "settings" ? "settings" : hash === "graph" ? "graph" : "chat");
}

window.addEventListener("hashchange", onHashChange);

async function checkHealth() {
  try {
    const response = await fetch("/api/health");
    if (response.ok) {
      status.className = "status ok";
      status.title = "Connected";
      statusText.textContent = "LINK / ONLINE";
    } else {
      throw new Error("bad status");
    }
  } catch {
    status.className = "status down";
    status.title = "Disconnected";
    statusText.textContent = "LINK / OFFLINE";
  }
}

function getCyColor(variable, fallback) {
  const value = getComputedStyle(document.body).getPropertyValue(variable).trim();
  return value || fallback;
}

function getCyStyle() {
  const accent = getCyColor("--accent", "#55c7f2");
  const text = getCyColor("--text", "#111827");
  const muted = getCyColor("--text-muted", "#7a8896");
  const surface = getCyColor("--surface", "#ffffff");
  const border = getCyColor("--border", "#c9daea");
  return [
    {
      selector: "node",
      style: {
        "background-color": surface,
        "border-color": border,
        "border-width": 2,
        label: "data(label)",
        color: text,
        "font-size": "12px",
        "text-valign": "center",
        "text-halign": "center",
        "text-wrap": "wrap",
        "text-max-width": "140px",
        width: "mapData(score, 0, 1, 28, 48)",
        height: "mapData(score, 0, 1, 28, 48)",
      },
    },
    {
      selector: "node.retrieved",
      style: {
        "background-color": accent,
        "border-color": accent,
        color: text,
        "font-weight": "bold",
      },
    },
    {
      selector: "node.neighbor",
      style: {
        "background-color": surface,
        "border-color": muted,
        color: muted,
      },
    },
    {
      selector: "edge",
      style: {
        width: 2,
        "line-color": border,
        "target-arrow-color": border,
        "target-arrow-shape": "triangle",
        "curve-style": "bezier",
        label: "data(relation)",
        color: muted,
        "font-size": "10px",
        "text-rotation": "autorotate",
        "text-margin-y": -8,
      },
    },
    {
      selector: "edge.references",
      style: {
        "line-style": "dashed",
      },
    },
    {
      selector: "edge.on-walk",
      style: {
        "line-color": accent,
        "target-arrow-color": accent,
        width: 4,
        "z-index": 999,
      },
    },
  ];
}

function renderGraph(result) {
  if (!result || !result.graph || !result.graph.nodes.length) {
    graphEmpty.style.display = "flex";
    cyContainer.style.display = "none";
    graphDetail.innerHTML = "";
    graphStats.textContent = "NO DATA";
    graphQuery.textContent = "";
    return;
  }

  graphEmpty.style.display = "none";
  cyContainer.style.display = "block";

  if (!cy) {
    cy = cytoscape({
      container: cyContainer,
      style: getCyStyle(),
      minZoom: 0.15,
      maxZoom: 3,
      wheelSensitivity: 0.3,
    });
    cy.on("tap", "node", (event) => {
      showNodeDetail(event.target);
    });
    cy.on("tap", "edge", (event) => {
      showEdgeDetail(event.target);
    });
    cy.on("tap", (event) => {
      if (event.target === cy) {
        graphDetail.innerHTML = "";
      }
    });
  } else {
    cy.style(getCyStyle());
  }

  const elements = [];
  for (const node of result.graph.nodes) {
    elements.push({
      data: {
        id: node.id,
        label: node.label,
        level: node.level,
        text: node.text,
        score: node.score,
        retrieved: node.retrieved,
      },
      classes: node.retrieved ? "retrieved" : "neighbor",
    });
  }
  for (const edge of result.graph.edges) {
    const classes = [edge.relation];
    if (edge.on_walk) {
      classes.push("on-walk");
    }
    elements.push({
      data: {
        id: `${edge.source}->${edge.target}:${edge.relation}`,
        source: edge.source,
        target: edge.target,
        relation: edge.relation,
        ref_kind: edge.ref_kind,
        on_walk: edge.on_walk,
      },
      classes: classes.join(" "),
    });
  }

  cy.elements().remove();
  cy.add(elements);
  const layout = cy.layout({
    name: "cose",
    padding: 48,
    nodeRepulsion: 12000,
    idealEdgeLength: 140,
    edgeElasticity: 100,
    gravity: 0.2,
    numIter: 1000,
    nodeDimensionsIncludeLabels: true,
    animate: true,
    animationDuration: 300,
  });
  layout.one("layoutstop", () => {
    cy.resize();
    cy.fit(cy.elements(), 48);
  });
  layout.run();

  graphQuery.textContent = result.question || result.trace?.query || "";
  const nodeCount = result.graph.nodes.length;
  const edgeCount = result.graph.edges.length;
  const walkCount = (result.walk_ids || []).length;
  graphStats.textContent = `${nodeCount} NODES / ${edgeCount} EDGES / ${walkCount} WALKS`;
}

function showNodeDetail(node) {
  const data = node.data();
  const lines = [
    `<strong>${escapeHtml(data.label)}</strong>`,
    `<span class="detail-meta">${escapeHtml(data.level || "node")} / score ${Number(data.score || 0).toFixed(3)}</span>`,
  ];
  if (data.text) {
    lines.push(`<p class="detail-text">${escapeHtml(data.text)}</p>`);
  }
  graphDetail.innerHTML = lines.join("");
}

function showEdgeDetail(edge) {
  const data = edge.data();
  const relation = data.relation || "edge";
  const ref = data.ref_kind ? ` (${data.ref_kind})` : "";
  graphDetail.innerHTML = `<strong>${escapeHtml(relation)}${escapeHtml(ref)}</strong><p class="detail-text">${escapeHtml(data.source)} &rarr; ${escapeHtml(data.target)}</p>`;
}

function showGraphForBubble(bubble) {
  const result = bubble._versions[bubble._index];
  if (!result) {
    return;
  }
  currentGraphResult = result;
  renderGraph(result);
  window.location.hash = "graph";
  switchView("graph");
}

graphFitBtn.addEventListener("click", () => {
  if (cy) {
    cy.fit(cy.elements(), 48);
  }
});

graphClearBtn.addEventListener("click", () => {
  currentGraphResult = null;
  renderGraph(null);
});

themeToggle.addEventListener("change", () => {
  if (cy && currentGraphResult) {
    renderGraph(currentGraphResult);
  }
});

onHashChange();
applySettings();
checkHealth();
setInterval(checkHealth, 5000);
