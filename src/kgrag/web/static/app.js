const STORAGE_KEY = "noa-kgrag-settings";

const DEFAULT_SETTINGS = {
  theme: "light",
  fontSize: "medium",
  autoScroll: true,
  showSources: true,
  topKNodes: 3,
  topKWalks: 3,
  maxContextTokens: 4096,
  minScore: 0,
  useCache: true,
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
const chatView = document.getElementById("chat-view");
const settingsView = document.getElementById("settings-view");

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
const useCacheToggle = document.getElementById("use-cache-toggle");
const clearCacheBtn = document.getElementById("clear-cache");
const cacheStatus = document.getElementById("cache-status");
const resetSettingsBtn = document.getElementById("reset-settings");

let settings = loadSettings();
let isAsking = false;
let isApplying = false;
let messageCount = 0;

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
  useCacheToggle.checked = settings.useCache;
  topKNodesValue.textContent = String(settings.topKNodes);
  topKWalksValue.textContent = String(settings.topKWalks);
  maxContextValue.textContent = String(settings.maxContextTokens);
  minScoreValue.textContent = formatMinScore(settings.minScore);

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
  settings.useCache = useCacheToggle.checked;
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

function getAskPayload(question, reCache) {
  return {
    question,
    top_k_nodes: settings.topKNodes,
    top_k_walks_per_node: settings.topKWalks,
    max_context_tokens: settings.maxContextTokens,
    min_node_score: settings.minScore,
    use_cache: settings.useCache,
    re_cache: reCache,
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
  if (loading) {
    const typing = document.createElement("div");
    typing.className = "bubble bot typing";
    typing.id = "typing";
    typing.textContent = "Đang tìm...";
    messages.appendChild(typing);
  } else {
    const typing = document.getElementById("typing");
    if (typing) {
      typing.remove();
    }
  }
  maybeScroll();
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
    bubble.querySelector(".bubble-tag").textContent = "Regenerating";
    bubble.querySelector(".bubble-meta").textContent = "";
    bubble.querySelector(".answer").textContent = "Đang tạo lại...";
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

function appendError(text) {
  appendBubble("bot error", escapeHtml(text));
}

async function ask(question, bubble = null, reCache = false) {
  if (isAsking) {
    return;
  }
  isAsking = true;

  if (bubble) {
    setBubbleLoading(bubble, true);
  } else {
    setGlobalLoading(true);
  }

  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(getAskPayload(question, reCache)),
    });
    const result = await response.json();
    if (!response.ok) {
      const text = result.error || `Lỗi ${response.status}`;
      if (bubble) {
        showBubbleError(bubble, text);
      } else {
        appendError(text);
      }
      return;
    }
    if (bubble) {
      bubble._versions.push(result);
      bubble._index = bubble._versions.length - 1;
      renderBubble(bubble);
    } else {
      createBotBubble(question, result);
    }
  } catch {
    if (bubble) {
      showBubbleError(bubble, "Không thể kết nối đến máy chủ.");
    } else {
      appendError("Không thể kết nối đến máy chủ.");
    }
  } finally {
    isAsking = false;
    if (bubble) {
      setBubbleLoading(bubble, false);
    } else {
      setGlobalLoading(false);
    }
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
useCacheToggle.addEventListener("change", updateSettingsFromUi);
clearCacheBtn.addEventListener("click", clearCache);
resetSettingsBtn.addEventListener("click", resetSettings);

function switchView(view) {
  if (view === "settings") {
    chatView.classList.remove("active");
    settingsView.classList.add("active");
    navChat.classList.remove("active");
    navSettings.classList.add("active");
  } else {
    settingsView.classList.remove("active");
    chatView.classList.add("active");
    navSettings.classList.remove("active");
    navChat.classList.add("active");
    input.focus();
  }
}

function onHashChange() {
  const hash = window.location.hash.replace("#", "");
  switchView(hash === "settings" ? "settings" : "chat");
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

applySettings();
onHashChange();
checkHealth();
setInterval(checkHealth, 5000);
