(function () {
  "use strict";

  const CFG = window.ZHIJIANG_CONFIG || {};
  const API_BASE = (CFG.API_BASE || "").replace(/\/+$/, "");

  const MEMBER_THEMES_LIGHT = {
    "嘉然": { color: "#E799B0", bg: "#FDF3F6", ink: "#9C3A5A", fan: "嘉心糖", official: "嘉然今天吃什么" },
    "贝拉": { color: "#DB7D74", bg: "#FDF3F2", ink: "#A13A31", fan: "贝极星", official: "贝拉kira" },
    "乃琳": { color: "#576690", bg: "#F1F3F8", ink: "#364369", fan: "奶淇琳", official: "乃琳Queen" },
    "向晚": { color: "#9AC8E2", bg: "#F0F8FC", ink: "#225F80", fan: "顶碗人", official: "向晚大魔王" },
    "心宜": { color: "#C93773", bg: "#FCEFF4", ink: "#9D2256", fan: "心球仪", official: "心宜不是心仪" },
    "思诺": { color: "#7252C0", bg: "#F4F1FB", ink: "#513399", fan: "小海诺", official: "思诺snow" }
  };

  const MEMBER_THEMES_DARK = {
    "嘉然": { color: "#EE9DB5", bg: "rgba(238, 157, 181, 0.13)", ink: "#F7C2D2", fan: "嘉心糖", official: "嘉然今天吃什么" },
    "贝拉": { color: "#E6867D", bg: "rgba(230, 134, 125, 0.13)", ink: "#F5B4AD", fan: "贝极星", official: "贝拉kira" },
    "乃琳": { color: "#8B9FD4", bg: "rgba(139, 159, 212, 0.14)", ink: "#C1CEF0", fan: "奶淇琳", official: "乃琳Queen" },
    "向晚": { color: "#8EC9E8", bg: "rgba(142, 201, 232, 0.13)", ink: "#BCE2F7", fan: "顶碗人", official: "向晚大魔王" },
    "心宜": { color: "#E45E96", bg: "rgba(228, 94, 150, 0.14)", ink: "#F8A1C6", fan: "心球仪", official: "心宜不是心仪" },
    "思诺": { color: "#A084E8", bg: "rgba(160, 132, 232, 0.14)", ink: "#CBBAF5", fan: "小海诺", official: "思诺snow" }
  };

  const MEMBER_THEMES = MEMBER_THEMES_LIGHT;

  const THEME_ICONS = {
    auto: `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="3" width="20" height="14" rx="2"/><line x1="8" y1="21" x2="16" y2="21"/><line x1="12" y1="17" x2="12" y2="21"/></svg>`,
    light: `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="5"/><line x1="12" y1="1" x2="12" y2="3"/><line x1="12" y1="21" x2="12" y2="23"/><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"/><line x1="18.36" y1="18.36" x2="19.78" y2="19.78"/><line x1="1" y1="12" x2="3" y2="12"/><line x1="21" y1="12" x2="23" y2="12"/><line x1="4.22" y1="19.78" x2="5.64" y2="18.36"/><line x1="18.36" y1="5.64" x2="19.78" y2="4.22"/></svg>`,
    dark: `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>`
  };
  const THEME_LABELS = { auto: "跟随系统", light: "浅色", dark: "深色" };
  const darkMediaQuery = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;

  const SCENE_LABELS = {
    solo: "单播",
    duo: "双播",
    group: "团播",
    special: "特别场次",
    unknown: "未标注"
  };
  const FEEDBACK_REASONS = [
    { value: "typo", label: "错别字 / 识别乱码" },
    { value: "wrong_speaker", label: "发言人标错" },
    { value: "wrong_scene", label: "场次标签错误" },
    { value: "timeline", label: "时间轴不同步" },
    { value: "wrong_video", label: "对应回放 / 分P错误" },
    { value: "missing_text", label: "漏词 / 缺失片段" },
    { value: "other", label: "其他" }
  ];

  const EXTRA_MEMBERS = new Set(["向晚"]);
  const MAX_EXPORT_ITEMS = 100;

  const state = {
    selectedUps: new Set(),
    selectedSpeakers: new Set(),
    selectedScenes: new Set(),
    showMoreMembers: false,
    currentPage: 1,
    totalPages: 0,
    totalHits: 0,
    pageLimit: 20,
    hasSearched: false,
    sidebarCollapsed: false,
    exportMode: false,
    exportSelected: new Map(),
    currentItems: [],
    announcementsExpanded: false,
    prevSearchState: null,
    activeSessionMeta: null,
    sessionViewMode: "compact",
    sessionOutline: null,
    sessionOutlineBvid: "",
    sessionOutlineLoading: false,
    sessionOutlineError: "",
    sessionActivePart: null,
    sessionJumpSec: null,
    lastSearchQuery: "",
    lastFuzzyExpanded: null,
    members: [],
    stats: null,
    site: {
      author_name: CFG.AUTHOR_NAME || "没品人类之一",
      author_bilibili_url: CFG.AUTHOR_BILIBILI_URL || "https://space.bilibili.com/396896138",
      author_email: CFG.AUTHOR_EMAIL || "ricohejr@gmail.com",
      github_url: CFG.GITHUB_REPO_URL || ""
    },
    feedback: {
      enabled: CFG.ENABLE_FEEDBACK === true,
      bilibiliUid: String(CFG.BILIBILI_UID || "").replace(/\D+/g, ""),
      submitting: new Set()
    },
    sessionToken: ""
  };

  const $ = (id) => document.getElementById(id);

  function esc(str) {
    return String(str || "").replace(/[&<>"]/g, (ch) => (
      { "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;" }[ch]
    ));
  }

  function formatNumber(n) {
    return Number(n || 0).toLocaleString("zh-CN");
  }

  function applyFeedbackConfig(payload) {
    if (!payload || typeof payload !== "object") return;
    if (typeof payload.enableFeedback === "boolean") {
      state.feedback.enabled = payload.enableFeedback;
    }
    if (payload.bilibiliUid != null) {
      state.feedback.bilibiliUid = String(payload.bilibiliUid).replace(/\D+/g, "");
    }
    if (typeof payload.sessionToken === "string" && payload.sessionToken.trim()) {
      state.sessionToken = payload.sessionToken.trim();
    }
  }

  function captureSessionHeader(resp) {
    if (!resp || !resp.headers) return;
    const tok = (resp.headers.get("X-ZJ-Token") || "").trim();
    if (tok) state.sessionToken = tok;
  }

  function buildDataHeaders() {
    return state.sessionToken ? { "X-ZJ-Token": state.sessionToken } : {};
  }

  async function refreshSessionToken() {
    try {
      const cRes = await fetch(`${API_BASE}/api/v1/config`, { cache: "no-store" });
      if (cRes.ok) {
        captureSessionHeader(cRes);
        applyFeedbackConfig(await cRes.json());
        return Boolean(state.sessionToken);
      }
    } catch (_) {}
    return false;
  }

  async function fetchProtectedApi(url) {
    let resp = await fetch(url, { headers: buildDataHeaders() });
    if (resp.status === 403) {
      let body = null;
      try { body = await resp.clone().json(); } catch (_) {}
      if (body && body.code === "session_expired") {
        await refreshSessionToken();
        resp = await fetch(url, { headers: buildDataHeaders() });
      }
    }
    return resp;
  }

  async function buildFriendlyApiError(resp, fallbackMsg = "") {
    let detail = "";
    let code = "";
    let retryAfter = 0;
    try {
      const errBody = await resp.clone().json();
      if (errBody && typeof errBody === "object") {
        if (typeof errBody.detail === "string") detail = errBody.detail.trim();
        if (typeof errBody.code === "string") code = errBody.code.trim();
        if (Number.isFinite(Number(errBody.retry_after))) retryAfter = Math.max(0, Math.round(Number(errBody.retry_after)));
      }
    } catch (_) {}
    if (!retryAfter) {
      const ra = parseInt(resp.headers.get("Retry-After") || "", 10);
      if (Number.isFinite(ra) && ra > 0) retryAfter = ra;
    }
    const isChineseDetail = Boolean(detail && /[\u4e00-\u9fff]/.test(detail));
    let message = isChineseDetail ? detail : "";
    if (!message) {
      if (resp.status === 429) {
        message = retryAfter > 0
          ? `操作太快触发频率保护啦，请稍等 ${retryAfter} 秒后再试。`
          : "查询或翻页太快啦，请稍等几秒后再试。";
      } else if (resp.status === 403) {
        if (code === "session_expired") {
          message = "页面停留时间较长，浏览会话已过期，请刷新页面后重试。";
        } else {
          message = "本次请求触发了防刷保护，请刷新页面后通过正常浏览器重试。";
        }
      } else if (resp.status === 400) {
        message = "当前筛选条件不太合法或超出翻页范围，请调整关键词、日期或筛选条件后重试。";
      } else if (resp.status === 504) {
        message = "本次检索耗时较长已超时，建议输入更具体的关键词，或缩小日期 / 成员筛选范围后重试。";
      } else if (resp.status === 502 || resp.status === 503) {
        message = "服务当前较忙或正在短暂更新，请稍等几秒后重试。";
      } else {
        message = fallbackMsg || `请求暂时未成功（状态码 ${resp.status}），请稍后重试。`;
      }
    }
    const err = new Error(message);
    err.status = resp.status;
    err.code = code;
    err.retryAfter = retryAfter;
    return err;
  }

  function getAuthorBilibiliUrl() {
    const uid = String(state.feedback.bilibiliUid || "").replace(/\D+/g, "");
    if (uid) return `https://space.bilibili.com/${uid}`;
    return state.site.author_bilibili_url || "https://space.bilibili.com/396896138";
  }

  function feedbackControlHtml(it) {
    const id = Number(it.id);
    if (!state.feedback.enabled) return "";
    const dmUrl = getAuthorBilibiliUrl();
    const reasonsHtml = FEEDBACK_REASONS.map((item) => `
      <button type="button" class="feedback-reason" data-feedback-reason="${item.value}" data-feedback-id="${id}">
        ${esc(item.label)}
      </button>`).join("");
    return `
      <div class="hit-feedback-row" data-feedback-row="${id}">
        <span class="feedback-prompt"><span class="label-desktop">识别结果准确吗？</span><span class="label-mobile">字幕准确吗</span></span>
        <button type="button" class="feedback-choice" data-feedback-verdict="1" data-feedback-id="${id}">准确</button>
        <button type="button" class="feedback-choice" data-feedback-open="${id}" aria-expanded="false" aria-controls="feedback-pop-${id}"><span class="label-desktop">不准确</span><span class="label-mobile">报错</span></button>
        <div class="feedback-popover hidden" id="feedback-pop-${id}" role="group" aria-label="字幕哪里不准确">
          <span class="feedback-popover-label">请选择原因</span>
          <div class="feedback-reasons">${reasonsHtml}</div>
          <div class="feedback-popover-dm">本站为个人备案，按规定不能开放留言、评论、回复等互动功能，因此无法在站内展示处理进度或直接回复你；如果想跟进处理结果，欢迎<a class="feedback-dm-link" href="${esc(dmUrl)}" target="_blank" rel="noopener noreferrer">B站私信站长</a>~</div>
        </div>
        <span class="feedback-inline-status" role="status"></span>
      </div>`;
  }

  function setFeedbackStatus(row, message, kind = "", autoHideMs = 0) {
    const el = row ? row.querySelector(".feedback-inline-status") : null;
    if (!el) return;
    clearTimeout(el._hideTimer);
    el.className = `feedback-inline-status${kind ? ` ${kind}` : ""}`;
    el.textContent = message || "";
    if (row) row.classList.toggle("is-showing-status", Boolean(message));
    if (message && autoHideMs > 0) {
      el._hideTimer = setTimeout(() => {
        if (el.textContent === message) {
          el.className = "feedback-inline-status";
          el.textContent = "";
          if (row) row.classList.remove("is-showing-status");
        }
      }, autoHideMs);
    }
  }

  function closeFeedbackPopover(row) {
    const pop = row ? row.querySelector(".feedback-popover") : null;
    if (pop) pop.classList.add("hidden");
    const openBtn = row ? row.querySelector("[data-feedback-open]") : null;
    if (openBtn) openBtn.setAttribute("aria-expanded", "false");
    const card = row ? row.closest(".hit-card") : null;
    if (card) card.classList.remove("is-popover-open");
  }

  async function submitSubtitleFeedback(subtitleId, isAccurate, reason, row) {
    const id = Number(subtitleId);
    if (!row || state.feedback.submitting.has(id)) return;
    state.feedback.submitting.add(id);
    row.querySelectorAll("button").forEach((btn) => { btn.disabled = true; });
    setFeedbackStatus(row, "");
    try {
      const resp = await fetch(`${API_BASE}/api/v1/feedback/subtitle`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          subtitle_id: String(id),
          search_query: $("qInput") ? $("qInput").value.trim() : "",
          is_accurate: isAccurate ? 1 : 0,
          reason: isAccurate ? null : reason
        })
      });
      let data = {};
      try { data = await resp.json(); } catch (_) {}
      if (!resp.ok) {
        if (resp.status === 403) {
          closeFeedbackPopover(row);
          setFeedbackStatus(row, data.detail || "反馈入口暂未开放", "is-error");
          return;
        }
        const message = typeof data.detail === "string"
          ? data.detail
          : (resp.status === 429 ? "反馈过于频繁，请稍后再试。" : "反馈提交失败，请稍后再试。");
        closeFeedbackPopover(row);
        setFeedbackStatus(row, message, "is-error", 2600);
        row.querySelectorAll("button").forEach((btn) => { btn.disabled = false; });
        return;
      }
      closeFeedbackPopover(row);
      setFeedbackStatus(
        row,
        data.message || "感谢反馈",
        "is-success",
        2200
      );
      row.querySelectorAll("button").forEach((btn) => { btn.disabled = false; });
    } catch (_) {
      closeFeedbackPopover(row);
      setFeedbackStatus(row, "网络暂时不可用，请稍后再试。", "is-error", 2600);
      row.querySelectorAll("button").forEach((btn) => { btn.disabled = false; });
    } finally {
      state.feedback.submitting.delete(id);
    }
  }

  async function submitNoResultFeedback(payload, btn, statusEl) {
    if (!btn || btn.disabled) return;
    const origText = btn.textContent;
    btn.disabled = true;
    btn.textContent = "提交中…";
    if (statusEl) {
      statusEl.className = "empty-feedback-status";
      statusEl.textContent = "";
    }
    try {
      const resp = await fetch(`${API_BASE}/api/v1/feedback/no-result`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      let data = {};
      try { data = await resp.json(); } catch (_) {}
      if (!resp.ok) {
        if (resp.status === 403) {
          btn.textContent = "反馈已关闭";
          if (statusEl) {
            statusEl.className = "empty-feedback-status is-error";
            statusEl.textContent = data.detail || "反馈入口暂未开放";
          }
          return;
        }
        const message = typeof data.detail === "string"
          ? data.detail
          : (resp.status === 429 ? "反馈过于频繁，请稍后再试。" : "反馈提交失败，请稍后再试。");
        btn.disabled = false;
        btn.textContent = origText;
        if (statusEl) {
          statusEl.className = "empty-feedback-status is-error";
          statusEl.textContent = message;
        }
        return;
      }
      btn.classList.add("is-submitted");
      btn.textContent = "已反馈 ✓";
      if (statusEl) {
        statusEl.className = "empty-feedback-status is-success";
        statusEl.textContent = data.message || `已收到反馈，站长将根据你搜索的「${payload.search_query}」筛查并修正结果~`;
      }
    } catch (_) {
      btn.disabled = false;
      btn.textContent = origText;
      if (statusEl) {
        statusEl.className = "empty-feedback-status is-error";
        statusEl.textContent = "网络暂时不可用，请稍后再试。";
      }
    }
  }

  function isDarkMode() {
    return document.documentElement.dataset.theme === "dark";
  }

  function getSavedThemeMode() {
    try {
      const m = localStorage.getItem("zj_theme") || "auto";
      return (m === "light" || m === "dark" || m === "auto") ? m : "auto";
    } catch (e) {
      return "auto";
    }
  }

  function updateThemeButton(mode) {
    const iconEl = $("themeIcon");
    const labelEl = $("themeLabel");
    const btn = $("themeToggleBtn");
    if (iconEl) iconEl.innerHTML = THEME_ICONS[mode] || THEME_ICONS.auto;
    if (labelEl) labelEl.textContent = THEME_LABELS[mode] || "跟随系统";
    if (btn) {
      const curText = isDarkMode() ? "当前深色" : "当前浅色";
      btn.title = `主题模式：${THEME_LABELS[mode] || "跟随系统"}（${curText}），点击切换`;
    }
  }

  function syncVisibleHitCardThemes() {
    document.querySelectorAll(".hit-card[data-up]").forEach((card) => {
      const t = getTheme(card.dataset.up || "");
      card.style.setProperty("--m-color", t.color);
      card.style.setProperty("--m-bg", t.bg);
      card.style.setProperty("--m-ink", t.ink);
    });
  }

  function applyThemeMode(mode, persist) {
    const safeMode = (mode === "light" || mode === "dark" || mode === "auto") ? mode : "auto";
    if (persist) {
      try { localStorage.setItem("zj_theme", safeMode); } catch (e) {}
    }
    const dark = safeMode === "dark" || (safeMode === "auto" && Boolean(darkMediaQuery && darkMediaQuery.matches));
    document.documentElement.dataset.themeMode = safeMode;
    document.documentElement.dataset.theme = dark ? "dark" : "light";
    updateThemeButton(safeMode);
    applyThemeAccent();
    renderMemberChips();
    renderSpeakerChips();
    renderLandingStatsAndCards();
    syncVisibleHitCardThemes();
    if (isSessionCompactActive() && state.currentItems.length) {
      renderHitsContainer();
      syncExportUI();
    }
  }

  function cycleThemeMode() {
    const order = ["auto", "light", "dark"];
    const cur = getSavedThemeMode();
    const next = order[(order.indexOf(cur) + 1) % order.length];
    applyThemeMode(next, true);
  }

  function getTheme(upName) {
    const dark = isDarkMode();
    const map = dark ? MEMBER_THEMES_DARK : MEMBER_THEMES_LIGHT;
    return map[upName] || (dark
      ? { color: "#849AD6", bg: "rgba(132, 154, 214, 0.16)", ink: "#C2D1F7", fan: "枝江", official: upName || "" }
      : { color: "#576690", bg: "#F1F3F8", ink: "#364369", fan: "枝江", official: upName || "" }
    );
  }

  function applyThemeAccent() {
    const root = document.documentElement;
    const activeUp = state.selectedUps.size === 1
      ? Array.from(state.selectedUps)[0]
      : (state.selectedSpeakers.size === 1 ? Array.from(state.selectedSpeakers)[0] : "");
    const t = getTheme(activeUp);
    root.style.setProperty("--accent", t.color);
    root.style.setProperty("--accent-bg", t.bg);
    root.style.setProperty("--accent-ink", t.ink);
    updateSearchPlaceholder();
  }

  function isDesktopSidebarViewport() {
    return window.innerWidth >= 960;
  }

  function updateSearchPlaceholder() {
    const input = $("qInput");
    if (!input) return;
    const ups = Array.from(state.selectedUps);
    const speakers = Array.from(state.selectedSpeakers);
    if (isMobileViewport() || (state.hasSearched && isDesktopSidebarViewport())) {
      if (ups.length > 0 && speakers.length > 0) {
        input.placeholder = `在${ups.join("/")}搜 ${speakers.join("/")} 发言…`;
      } else if (speakers.length > 0) {
        input.placeholder = `搜 ${speakers.join("、")} 发言的台词…`;
      } else if (ups.length > 0) {
        input.placeholder = `在 ${ups.join("、")}直播间 搜台词…`;
      } else {
        input.placeholder = isMobileViewport()
          ? "搜台词、热梗、名场面…"
          : "搜台词、热梗…（空格分隔多词）";
      }
      return;
    }
    if (ups.length > 0 && speakers.length > 0) {
      input.placeholder = `在 ${ups.join("、")}直播间 中搜索 ${speakers.join("、")} 发言的台词、热梗或名场面…（空格分隔多词）`;
    } else if (speakers.length > 0) {
      input.placeholder = `跨全部直播间搜索 ${speakers.join("、")} 发言的台词、热梗或名场面…（空格分隔多词）`;
    } else if (ups.length === 1) {
      const upName = ups[0];
      const upStat = state.stats && state.stats.by_up
        ? state.stats.by_up.find((u) => u.up_name === upName)
        : null;
      const countText = upStat ? ` ${Math.round(upStat.subtitle_lines / 10000)} 万+ 条` : "";
      input.placeholder = `在 ${upName}直播间 的${countText}字幕中搜索台词、热梗或名场面…（空格分隔多词）`;
    } else if (ups.length > 1) {
      input.placeholder = `在 ${ups.join("、")}直播间 的字幕中搜索台词、热梗或名场面…（空格分隔多词）`;
    } else {
      input.placeholder = "搜台词、搜热梗、搜名场面… 如：玉米粑粑 / 我不甘心 / 爆了 / 勇敢 / 搞清楚 / 只有我知道（空格分隔多词）";
    }
  }

  function highlightText(text, q, expandedMap) {
    let out = esc(text);
    const terms = new Set((q || "").trim().split(/\s+/).filter(Boolean));
    if (expandedMap) {
      Object.values(expandedMap).forEach((arr) => {
        (arr || []).forEach((v) => terms.add(v));
      });
    }
    const sorted = Array.from(terms).sort((a, b) => b.length - a.length);
    for (const t of sorted) {
      const safe = t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      if (!safe) continue;
      out = out.replace(new RegExp(safe, "gi"), (m) => `<mark>${m}</mark>`);
    }
    return out;
  }

  function hasActiveQueryCondition() {
    const q = $("qInput").value.trim();
    const bvid = $("bvidFilter").value.trim();
    const df = $("dateFrom").value;
    const dt = $("dateTo").value;
    return Boolean(q || bvid || df || dt);
  }

  function setDesktopSidebarCollapsed(collapsed) {
    state.sidebarCollapsed = Boolean(collapsed);
    document.body.classList.toggle("is-desktop-sidebar-collapsed", state.sidebarCollapsed && state.hasSearched);
    const collapseBtn = $("desktopSidebarCollapseBtn");
    if (collapseBtn) {
      collapseBtn.setAttribute("aria-expanded", state.sidebarCollapsed ? "false" : "true");
    }
  }

  function showLandingMode() {
    state.hasSearched = false;
    $("landingBoard").classList.remove("hidden");
    $("resultsSection").classList.add("hidden");
    document.body.classList.remove("is-results-view", "is-desktop-sidebar-collapsed", "is-export-mode");
    updateSearchPlaceholder();
    updateDesktopSidebarState();
    syncExportUI();
  }

  function showResultsMode() {
    state.hasSearched = true;
    $("landingBoard").classList.add("hidden");
    $("resultsSection").classList.remove("hidden");
    document.body.classList.add("is-results-view");
    document.body.classList.toggle("is-desktop-sidebar-collapsed", state.sidebarCollapsed);
    document.body.classList.toggle("is-export-mode", state.exportMode && !isMobileViewport());
    updateSearchPlaceholder();
    updateDesktopSidebarState();
    syncExportUI();
  }

  function showExportStatus(message, kind = "", autoHideMs = 0) {
    const el = $("exportStatusMsg");
    if (!el) return;
    clearTimeout(el._timer);
    if (!message) {
      el.className = "export-status-msg hidden";
      el.textContent = "";
      return;
    }
    el.className = `export-status-msg${kind ? ` ${kind}` : ""}`;
    el.textContent = message;
    if (autoHideMs > 0) {
      el._timer = setTimeout(() => {
        if (el.textContent === message) {
          el.className = "export-status-msg hidden";
          el.textContent = "";
        }
      }, autoHideMs);
    }
  }

  function pulseExportLimitPill() {
    const pill = $("exportCountPill");
    if (!pill) return;
    pill.classList.remove("is-limit");
    void pill.offsetWidth;
    pill.classList.add("is-limit");
    clearTimeout(pill._limitTimer);
    pill._limitTimer = setTimeout(() => {
      if (state.exportSelected.size < MAX_EXPORT_ITEMS) {
        pill.classList.remove("is-limit");
      }
    }, 900);
  }

  function setExportMode(enabled) {
    state.exportMode = Boolean(enabled);
    document.body.classList.toggle("is-export-mode", state.exportMode && state.hasSearched && !isMobileViewport());
    if (!state.exportMode) {
      showExportStatus("");
    }
    if (isSessionCompactActive() && state.currentItems.length) {
      renderHitsContainer();
    }
    syncExportUI();
  }

  function syncExportUI() {
    const idleView = $("exportIdleView");
    const activeView = $("exportActiveView");
    const startLabel = $("exportStartBtnLabel");
    const countText = $("exportCountText");
    const countPill = $("exportCountPill");
    const progressFill = $("exportProgressFill");
    const selectPageBtn = $("exportSelectPageBtn");
    const clearSelBtn = $("exportClearSelBtn");
    const downloadBtn = $("exportDownloadBtn");
    const downloadLabel = $("exportDownloadLabel");
    const downloadXmlBtn = $("exportDownloadXmlBtn");
    const downloadXmlLabel = $("exportDownloadXmlLabel");
    const collapsedExportGroup = $("desktopCollapsedExportGroup");
    const collapsedExportBtn = $("desktopCollapsedExportBtn");
    const collapsedExportXmlBtn = $("desktopCollapsedExportXmlBtn");

    const count = state.exportSelected.size;
    const active = state.exportMode && state.hasSearched && !isMobileViewport();

    if (idleView) idleView.classList.toggle("hidden", active);
    if (activeView) activeView.classList.toggle("hidden", !active);
    if (startLabel) {
      startLabel.textContent = count > 0 ? `继续选择并导出（已选 ${count} 条）` : "选择并导出结果";
    }
    if (countText) countText.textContent = String(count);
    if (countPill) countPill.classList.toggle("is-limit", count >= MAX_EXPORT_ITEMS);
    if (progressFill) {
      progressFill.style.width = `${Math.min(100, (count / MAX_EXPORT_ITEMS) * 100)}%`;
    }

    const pageIds = state.currentItems.map((it) => Number(it.id));
    const allPageSelected = pageIds.length > 0 && pageIds.every((id) => state.exportSelected.has(id));
    if (selectPageBtn) {
      selectPageBtn.disabled = pageIds.length === 0;
      selectPageBtn.textContent = allPageSelected ? "取消当页" : "全选当页";
    }
    if (clearSelBtn) {
      clearSelBtn.disabled = count === 0;
    }
    if (downloadBtn) {
      downloadBtn.disabled = count === 0;
    }
    if (downloadLabel) {
      downloadLabel.textContent = "导出 CSV";
    }
    if (downloadXmlBtn) {
      downloadXmlBtn.disabled = count === 0;
    }
    if (downloadXmlLabel) {
      downloadXmlLabel.textContent = "导出 XML";
    }
    if (collapsedExportGroup) {
      collapsedExportGroup.classList.toggle("hidden", !(active && count > 0));
    }
    if (collapsedExportBtn) {
      collapsedExportBtn.textContent = `导出 CSV（${count} 条）`;
    }
    if (collapsedExportXmlBtn) {
      collapsedExportXmlBtn.textContent = `导出 XML（${count} 条）`;
    }
    const mobileExportTip = $("mobileExportTip");
    if (mobileExportTip) {
      mobileExportTip.classList.toggle("is-empty", state.currentItems.length === 0);
    }

    document.querySelectorAll(".hit-card[data-sub-id]").forEach((card) => {
      const id = Number(card.dataset.subId);
      const checked = state.exportSelected.has(id);
      card.classList.toggle("is-selected", checked);
      const cb = card.querySelector(".hit-select-checkbox");
      if (cb && cb.checked !== checked) cb.checked = checked;
      const txt = card.querySelector(".hit-select-text");
      if (txt) txt.textContent = checked ? "已选" : "选择";
    });
    document.querySelectorAll(".tr-row[data-sub-id]").forEach((row) => {
      const id = Number(row.dataset.subId);
      const checked = state.exportSelected.has(id);
      row.classList.toggle("is-selected", checked);
      const cb = row.querySelector(".tr-select-cb");
      if (cb && cb.checked !== checked) cb.checked = checked;
    });
  }

  function toggleExportItem(subId) {
    const id = Number(subId);
    if (!Number.isFinite(id)) return false;
    if (state.exportSelected.has(id)) {
      state.exportSelected.delete(id);
      if (state.exportSelected.size < MAX_EXPORT_ITEMS) {
        showExportStatus("");
      }
      syncExportUI();
      return true;
    }
    if (state.exportSelected.size >= MAX_EXPORT_ITEMS) {
      pulseExportLimitPill();
      showExportStatus(`单次最多选择 ${MAX_EXPORT_ITEMS} 条，请先取消部分条目或直接导出`, "is-warn", 3200);
      syncExportUI();
      return false;
    }
    const item = state.currentItems.find((it) => Number(it.id) === id);
    if (!item) return false;
    state.exportSelected.set(id, item);
    syncExportUI();
    return true;
  }

  function toggleSelectCurrentPage() {
    if (!state.currentItems.length) return;
    const allSelected = state.currentItems.every((it) => state.exportSelected.has(Number(it.id)));
    if (allSelected) {
      state.currentItems.forEach((it) => state.exportSelected.delete(Number(it.id)));
      showExportStatus("");
      syncExportUI();
      return;
    }
    let added = 0;
    let skipped = 0;
    for (const it of state.currentItems) {
      const id = Number(it.id);
      if (state.exportSelected.has(id)) continue;
      if (state.exportSelected.size >= MAX_EXPORT_ITEMS) {
        skipped += 1;
        continue;
      }
      state.exportSelected.set(id, it);
      added += 1;
    }
    if (skipped > 0) {
      pulseExportLimitPill();
      const msg = added > 0
        ? `已达 ${MAX_EXPORT_ITEMS} 条上限，已自动选中当页前 ${added} 条`
        : `已达 ${MAX_EXPORT_ITEMS} 条上限，请先取消部分条目或直接导出`;
      showExportStatus(msg, "is-warn", 3400);
    } else {
      showExportStatus("");
    }
    syncExportUI();
  }

  function clearExportSelection() {
    if (state.exportSelected.size === 0) return;
    state.exportSelected.clear();
    showExportStatus("");
    syncExportUI();
  }

  function csvCell(val) {
    const s = String(val == null ? "" : val).replace(/\r\n|\r|\n/g, " ");
    return `"${s.replace(/"/g, '""')}"`;
  }

  function formatExportRoom(it) {
    const isUnattr = !it.up_name || it.up_name === "A-SOUL" || it.up_name === "unknown" || it.up_name === "未知";
    return isUnattr ? "未区分直播间" : it.up_name;
  }

  function formatExportSpeaker(it) {
    if (it.speaker_name) return it.speaker_name;
    if (it.scene_type === "solo" && it.up_name) return `${it.up_name} (单播默认)`;
    return "未标注";
  }

  function xmlEscape(val) {
    return String(val == null ? "" : val)
      .replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F\uFFFE\uFFFF]/g, "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&apos;");
  }

  function buildExportRecord(it) {
    const links = buildJumpLinks(it);
    const titleText = it.part_title && it.part_title !== it.title
      ? `${it.title || ""} · ${it.part_title}`
      : (it.title || "");
    const timeRange = it.end_hms ? `${it.start_hms || ""} ~ ${it.end_hms}` : (it.start_hms || "");
    const pageNum = Number(it.page || 1);
    return {
      id: it.id != null ? String(it.id) : "",
      room: formatExportRoom(it),
      speaker: formatExportSpeaker(it),
      pub_date: it.pub_date || "",
      bvid: it.bvid || "",
      page: pageNum,
      page_label: `P${pageNum}`,
      title: titleText,
      content: it.content || "",
      time_range: timeRange,
      start_sec: it.start_sec != null && Number.isFinite(Number(it.start_sec)) ? Math.max(0, Math.floor(Number(it.start_sec))) : "",
      end_sec: it.end_sec != null && Number.isFinite(Number(it.end_sec)) ? Math.max(0, Math.floor(Number(it.end_sec))) : "",
      jump_url: links.copyUrl
    };
  }

  function buildExportFilename(ext, count) {
    const now = new Date();
    const pad = (n) => String(n).padStart(2, "0");
    const stamp = `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}_${pad(now.getHours())}${pad(now.getMinutes())}`;
    const rawTag = ($("qInput") && $("qInput").value.trim()) || ($("bvidFilter") && $("bvidFilter").value.trim()) || "检索结果";
    const safeTag = rawTag.replace(/[\\/:*?"<>|\s]+/g, "_").slice(0, 24) || "检索结果";
    return `枝江字幕_${safeTag}_${stamp}_${count}条.${ext}`;
  }

  function triggerBlobDownload(content, mimeType, filename) {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.style.display = "none";
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 1200);
  }

  function exportSelectedToCsv() {
    const items = Array.from(state.exportSelected.values());
    if (!items.length) return;

    const header = ["直播间", "发言人", "发布日期", "场次(BV号)", "分P", "场次标题", "字幕内容", "跳转时间", "跳转链接"];
    const lines = [header.map(csvCell).join(",")];

    for (const it of items) {
      const rec = buildExportRecord(it);
      lines.push([
        rec.room,
        rec.speaker,
        rec.pub_date,
        rec.bvid,
        rec.page_label,
        rec.title,
        rec.content,
        rec.time_range,
        rec.jump_url
      ].map(csvCell).join(","));
    }

    const csvContent = "\uFEFF" + lines.join("\r\n");
    triggerBlobDownload(csvContent, "text/csv;charset=utf-8;", buildExportFilename("csv", items.length));
    showExportStatus(`已在本地生成并导出 ${items.length} 条至 CSV`, "is-success", 2800);
  }

  function exportSelectedToXml() {
    const items = Array.from(state.exportSelected.values());
    if (!items.length) return;

    const queryText = ($("qInput") && $("qInput").value.trim()) || ($("bvidFilter") && $("bvidFilter").value.trim()) || "";
    const exportedAt = new Date().toISOString();
    const lines = [
      '<?xml version="1.0" encoding="UTF-8"?>',
      `<zhijiang_subtitles exported_at="${xmlEscape(exportedAt)}" query="${xmlEscape(queryText)}" count="${items.length}">`
    ];

    items.forEach((it, idx) => {
      const rec = buildExportRecord(it);
      const idAttr = rec.id ? ` id="${xmlEscape(rec.id)}"` : "";
      lines.push(`  <item index="${idx + 1}"${idAttr}>`);
      lines.push(`    <room>${xmlEscape(rec.room)}</room>`);
      lines.push(`    <speaker>${xmlEscape(rec.speaker)}</speaker>`);
      lines.push(`    <pub_date>${xmlEscape(rec.pub_date)}</pub_date>`);
      lines.push(`    <bvid>${xmlEscape(rec.bvid)}</bvid>`);
      lines.push(`    <page>${xmlEscape(rec.page)}</page>`);
      lines.push(`    <title>${xmlEscape(rec.title)}</title>`);
      lines.push(`    <content>${xmlEscape(rec.content)}</content>`);
      lines.push(`    <time_range>${xmlEscape(rec.time_range)}</time_range>`);
      if (rec.start_sec !== "") lines.push(`    <start_sec>${rec.start_sec}</start_sec>`);
      if (rec.end_sec !== "") lines.push(`    <end_sec>${rec.end_sec}</end_sec>`);
      lines.push(`    <jump_url>${xmlEscape(rec.jump_url)}</jump_url>`);
      lines.push("  </item>");
    });

    lines.push("</zhijiang_subtitles>");
    const xmlContent = lines.join("\r\n") + "\r\n";
    triggerBlobDownload(xmlContent, "application/xml;charset=utf-8;", buildExportFilename("xml", items.length));
    showExportStatus(`已在本地生成并导出 ${items.length} 条至 XML`, "is-success", 2800);
  }

  function getAllMembers() {
    return state.members.length
      ? state.members
      : Object.keys(MEMBER_THEMES).map((up_name) => ({ up_name, ...MEMBER_THEMES[up_name] }));
  }

  function getVisibleMembers() {
    const all = getAllMembers();
    return state.showMoreMembers ? all : all.filter((m) => !EXTRA_MEMBERS.has(m.up_name));
  }

  function setShowMoreMembers(checked) {
    const next = Boolean(checked);
    if (state.showMoreMembers === next) return;
    state.showMoreMembers = next;
    let selectionChanged = false;
    if (!next) {
      EXTRA_MEMBERS.forEach((name) => {
        if (state.selectedUps.delete(name)) selectionChanged = true;
        if (state.selectedSpeakers.delete(name)) selectionChanged = true;
      });
    }
    const sheetMore = $("sheetMoreMembersToggle");
    if (sheetMore) sheetMore.checked = state.showMoreMembers;
    applyThemeAccent();
    renderMemberChips();
    renderSpeakerChips();
    renderLandingStatsAndCards();
    updateMobileFilterBadge();
    if (selectionChanged && hasActiveQueryCondition()) {
      runSearch(1, false);
    }
  }

  function centerChipInStrip(strip, chipEl) {
    if (!strip || !chipEl || !isMobileViewport()) return;
    const stripRect = strip.getBoundingClientRect();
    const chipRect = chipEl.getBoundingClientRect();
    const targetLeft = strip.scrollLeft + (chipRect.left - stripRect.left) - (stripRect.width / 2) + (chipRect.width / 2);
    const maxScroll = Math.max(0, strip.scrollWidth - strip.clientWidth);
    const clamped = Math.max(0, Math.min(maxScroll, targetLeft));
    strip.scrollTo({ left: clamped, behavior: "smooth" });
  }

  function renderMemberChips(focusUpName) {
    const wrap = $("memberStrip");
    const prevTrack = wrap.querySelector(".strip-chips-track");
    const prevScroll = prevTrack ? prevTrack.scrollLeft : 0;
    const members = getVisibleMembers();

    const allActive = state.selectedUps.size === 0 ? "active" : "";
    const allChipStyle = isDarkMode()
      ? "--chip-color:#849AD6;--chip-bg:rgba(132,154,214,0.16);--chip-ink:#D4E0FC;"
      : "--chip-color:#576690;--chip-bg:#F1F3F8;--chip-ink:#1B2232;";
    const roomCaveat = "第三方录播补全的早期及缺失双播/团播/特别场次未区分所属直播间，筛选任意直播间时均会一并展示";
    const labelHtml = `
      <span class="strip-label">
        <span>直播间<span class="strip-label-hint">（可多选）</span></span>
        <span class="sidebar-info-tip" tabindex="0" role="note" aria-label="${esc(roomCaveat)}">
          <span class="sidebar-info-icon" aria-hidden="true">?</span>
          <span class="sidebar-info-popover" role="tooltip">${esc(roomCaveat)}</span>
        </span>
      </span>
    `;
    const allBtn = `
      <button type="button" class="member-chip ${allActive}"
        data-up="" style="${allChipStyle}">
        <span class="label-desktop">全部直播间</span>
        <span class="label-mobile">全部</span>
      </button>
    `;
    const memberBtns = members.map((m) => {
      const t = getTheme(m.up_name);
      const color = isDarkMode() ? t.color : (m.color || t.color);
      const active = state.selectedUps.has(m.up_name) ? "active" : "";
      return `
        <button type="button" class="member-chip ${active}" data-up="${esc(m.up_name)}"
          style="--chip-color:${color};--chip-bg:${t.bg};--chip-ink:${t.ink};">
          <span class="color-dot" style="background:${color};"></span>
          ${esc(m.up_name)}
        </button>
      `;
    }).join("");
    const moreToggle = `
      <label class="more-members-check" title="勾选后显示向晚">
        <input type="checkbox" name="member_strip_more_members" class="more-members-toggle" autocomplete="off" ${state.showMoreMembers ? "checked" : ""} />
        <span>显示更多人物</span>
      </label>
    `;

    wrap.innerHTML = labelHtml + `<div class="strip-chips-track">${allBtn + memberBtns}</div>` + moreToggle;
    const track = wrap.querySelector(".strip-chips-track");
    if (track) {
      track.scrollLeft = prevScroll;
      if (focusUpName !== undefined && isMobileViewport()) {
        const targetBtn = Array.from(track.querySelectorAll(".member-chip")).find((b) => (b.dataset.up || "") === focusUpName);
        if (targetBtn) centerChipInStrip(track, targetBtn);
      }
    }
    wrap.querySelectorAll(".member-chip").forEach((btn) => {
      btn.addEventListener("click", () => toggleMember(btn.dataset.up || "", false));
    });
    const sheetMore = $("sheetMoreMembersToggle");
    if (sheetMore) sheetMore.checked = state.showMoreMembers;
    const moreInput = wrap.querySelector(".more-members-toggle");
    if (moreInput) {
      moreInput.addEventListener("change", (e) => setShowMoreMembers(e.target.checked));
    }
  }

  function renderSpeakerChips(focusSpeakerName) {
    const wrap = $("speakerStrip");
    if (!wrap) return;
    const prevTrack = wrap.querySelector(".strip-chips-track");
    const prevScroll = prevTrack ? prevTrack.scrollLeft : 0;
    const members = getVisibleMembers();

    const allActive = state.selectedSpeakers.size === 0 ? "active" : "";
    const allChipStyle = isDarkMode()
      ? "--chip-color:#849AD6;--chip-bg:rgba(132,154,214,0.16);--chip-ink:#D4E0FC;"
      : "--chip-color:#576690;--chip-bg:#F1F3F8;--chip-ink:#1B2232;";
    const speakerCaveat = "发言人识别由声纹识别实现，可能出现错误，单播默认发言人为本人";
    const labelHtml = `
      <span class="strip-label">
        <span>发言人<span class="strip-label-hint">（可多选）</span></span>
        <span class="sidebar-info-tip" tabindex="0" role="note" aria-label="${esc(speakerCaveat)}">
          <span class="sidebar-info-icon" aria-hidden="true">?</span>
          <span class="sidebar-info-popover" role="tooltip">${esc(speakerCaveat)}</span>
        </span>
      </span>
    `;
    const allBtn = `
      <button type="button" class="member-chip ${allActive}"
        data-speaker="" style="${allChipStyle}">
        <span class="label-desktop">全部发言人</span>
        <span class="label-mobile">不限</span>
      </button>
    `;
    const speakerBtns = members.map((m) => {
      const t = getTheme(m.up_name);
      const color = isDarkMode() ? t.color : (m.color || t.color);
      const active = state.selectedSpeakers.has(m.up_name) ? "active" : "";
      return `
        <button type="button" class="member-chip ${active}" data-speaker="${esc(m.up_name)}"
          style="--chip-color:${color};--chip-bg:${t.bg};--chip-ink:${t.ink};">
          <span class="color-dot" style="background:${color};"></span>
          ${esc(m.up_name)}
        </button>
      `;
    }).join("");
    const moreToggle = `
      <label class="more-members-check" title="勾选后显示向晚">
        <input type="checkbox" name="speaker_strip_more_members" class="more-members-toggle" autocomplete="off" ${state.showMoreMembers ? "checked" : ""} />
        <span>显示更多人物</span>
      </label>
    `;

    wrap.innerHTML = labelHtml + `<div class="strip-chips-track">${allBtn + speakerBtns}</div>` + moreToggle;
    const track = wrap.querySelector(".strip-chips-track");
    if (track) {
      track.scrollLeft = prevScroll;
      if (focusSpeakerName !== undefined && isMobileViewport()) {
        const targetBtn = Array.from(track.querySelectorAll(".member-chip")).find((b) => (b.dataset.speaker || "") === focusSpeakerName);
        if (targetBtn) centerChipInStrip(track, targetBtn);
      }
    }
    wrap.querySelectorAll(".member-chip").forEach((btn) => {
      btn.addEventListener("click", () => toggleSpeaker(btn.dataset.speaker || ""));
    });
    const sheetMore = $("sheetMoreMembersToggle");
    if (sheetMore) sheetMore.checked = state.showMoreMembers;
    const moreInput = wrap.querySelector(".more-members-toggle");
    if (moreInput) {
      moreInput.addEventListener("change", (e) => setShowMoreMembers(e.target.checked));
    }
  }

  function renderSceneChips() {
    const wrap = $("sceneStrip");
    if (!wrap) return;
    wrap.querySelectorAll(".scene-chip").forEach((btn) => {
      const sc = btn.dataset.scene || "";
      const isActive = sc === "" ? state.selectedScenes.size === 0 : state.selectedScenes.has(sc);
      btn.classList.toggle("active", isActive);
    });
  }

  function toggleMember(upName, focusInput, exclusive) {
    if (!upName) {
      state.selectedUps.clear();
    } else if (exclusive) {
      if (EXTRA_MEMBERS.has(upName)) state.showMoreMembers = true;
      state.selectedUps.clear();
      state.selectedUps.add(upName);
    } else {
      if (state.selectedUps.has(upName)) {
        state.selectedUps.delete(upName);
      } else {
        if (EXTRA_MEMBERS.has(upName)) state.showMoreMembers = true;
        state.selectedUps.add(upName);
      }
      const totalMembers = getAllMembers().length || 6;
      if (state.selectedUps.size >= totalMembers) {
        state.selectedUps.clear();
      }
    }
    applyThemeAccent();
    renderMemberChips(upName);
    updateMobileFilterBadge();
    if (hasActiveQueryCondition()) {
      runSearch(1, false);
    } else {
      showLandingMode();
      if (focusInput) {
        $("qInput").focus();
      }
    }
  }

  function isMobileViewport() {
    return window.innerWidth <= 640;
  }

  function isMobileDevice() {
    return /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent || "") || isMobileViewport();
  }

  function formatShortHms(secVal) {
    const total = Math.max(0, Math.floor(Number(secVal || 0)));
    const h = Math.floor(total / 3600);
    const m = Math.floor((total % 3600) / 60);
    const s = total % 60;
    const pad = (n) => String(n).padStart(2, "0");
    return h > 0 ? `${pad(h)}:${pad(m)}:${pad(s)}` : `${pad(m)}:${pad(s)}`;
  }

  function buildJumpLinks(it) {
    const sec = Math.max(0, Math.floor(Number(it.start_sec || 0)));
    const page = Number(it.page || 1);
    const qs = page > 1 ? `p=${page}&t=${sec}` : `t=${sec}`;
    const desktopUrl = it.jump_url || `https://www.bilibili.com/video/${it.bvid}/?${qs}`;
    const mobileWebUrl = `https://m.bilibili.com/video/${it.bvid}?${qs}`;
    const appUrl = `bilibili://video/${it.bvid}?${qs}&start_progress=${sec * 1000}`;
    return {
      href: isMobileDevice() ? mobileWebUrl : desktopUrl,
      copyUrl: desktopUrl,
      appUrl,
      shortHms: formatShortHms(it.start_sec)
    };
  }

  function copyTextSafe(text) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      return navigator.clipboard.writeText(text).catch(() => fallbackCopyText(text));
    }
    return fallbackCopyText(text);
  }

  function fallbackCopyText(text) {
    return new Promise((resolve, reject) => {
      try {
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.setAttribute("readonly", "");
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        const ok = document.execCommand("copy");
        document.body.removeChild(ta);
        if (ok) resolve();
        else reject(new Error("copy failed"));
      } catch (e) {
        reject(e);
      }
    });
  }

  const SORT_SHORT_LABELS = {
    date_desc: "日期倒序",
    date_asc: "日期正序",
    relevance: "按相关度"
  };

  function syncModalBodyLock() {
    const anyModalOpen = ["aboutModal", "qaModal", "changelogModal", "shareCardModal"].some((id) => {
      const el = $(id);
      return el && !el.classList.contains("hidden") && !el.classList.contains("is-closing");
    });
    const sheetEl = $("mobileFilterSheet");
    const sheetOpen = Boolean(
      sheetEl &&
      sheetEl.classList.contains("is-open") &&
      !sheetEl.classList.contains("is-closing") &&
      isMobileViewport()
    );
    const locked = anyModalOpen || sheetOpen;
    document.documentElement.classList.toggle("modal-open", locked);
    document.body.classList.toggle("modal-open", locked);
  }

  function closeModalAnimated(modalEl) {
    if (!modalEl || modalEl.classList.contains("hidden") || modalEl.classList.contains("is-closing")) return;
    clearTimeout(modalEl._closeTimer);
    if (window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      modalEl.classList.add("hidden");
      syncModalBodyLock();
      return;
    }
    modalEl.classList.add("is-closing");
    syncModalBodyLock();
    modalEl._closeTimer = setTimeout(() => {
      modalEl.classList.remove("is-closing");
      modalEl.classList.add("hidden");
      syncModalBodyLock();
    }, 155);
  }

  function openModalAnimated(modalEl) {
    if (!modalEl) return;
    clearTimeout(modalEl._closeTimer);
    modalEl.classList.remove("is-closing", "hidden");
    const card = modalEl.querySelector(".modal-card");
    if (card) {
      card.style.transform = "";
      card.style.transition = "";
    }
    modalEl.style.opacity = "";
    syncModalBodyLock();
  }

  function attachSheetSwipeDismiss(backdropEl, cardSelector, scrollSelector, onClose) {
    if (!backdropEl) return;
    const card = backdropEl.querySelector(cardSelector);
    if (!card) return;
    let startY = 0;
    let startTime = 0;
    let currentDy = 0;
    let dragging = false;

    const resetStyles = () => {
      card.style.transform = "";
      card.style.transition = "";
      backdropEl.style.opacity = "";
      backdropEl.style.transition = "";
    };

    card.addEventListener("touchstart", (e) => {
      if (!isMobileViewport() || e.touches.length !== 1) return;
      if (e.target.closest("input, select, textarea")) return;
      const onHeader = Boolean(e.target.closest(".sheet-handle, .filter-sheet-head, .modal-head"));
      const scrollEl = scrollSelector ? card.querySelector(scrollSelector) : card;
      const atTop = !scrollEl || scrollEl.scrollTop <= 0;
      if (!onHeader && !atTop) return;
      startY = e.touches[0].clientY;
      startTime = Date.now();
      currentDy = 0;
      dragging = true;
    }, { passive: true });

    card.addEventListener("touchmove", (e) => {
      if (!dragging || e.touches.length !== 1) return;
      const dy = e.touches[0].clientY - startY;
      if (dy <= 0) {
        if (currentDy > 0) {
          currentDy = 0;
          card.style.transform = "";
          backdropEl.style.opacity = "";
        }
        return;
      }
      if (dy < 6 && currentDy === 0) return;
      const scrollEl = scrollSelector ? card.querySelector(scrollSelector) : card;
      if (scrollEl && scrollEl.scrollTop > 0 && currentDy === 0) {
        dragging = false;
        return;
      }
      if (e.cancelable) e.preventDefault();
      currentDy = dy;
      card.style.animation = "none";
      card.style.transition = "none";
      card.style.transform = `translateY(${dy}px)`;
      const fade = Math.max(0.25, 1 - dy / 340);
      backdropEl.style.transition = "none";
      backdropEl.style.opacity = String(fade);
    }, { passive: false });

    const finishDrag = () => {
      if (!dragging) return;
      dragging = false;
      if (currentDy <= 0) {
        card.style.animation = "";
        return;
      }
      const elapsed = Math.max(1, Date.now() - startTime);
      const velocity = currentDy / elapsed;
      if (currentDy > 78 || velocity > 0.55) {
        card.style.transition = "transform 0.16s ease-in";
        card.style.transform = "translateY(100%)";
        backdropEl.style.transition = "opacity 0.16s ease-in";
        backdropEl.style.opacity = "0";
        setTimeout(() => {
          card.style.animation = "";
          resetStyles();
          onClose(true);
        }, 160);
      } else {
        card.style.transition = "transform 0.2s cubic-bezier(0.22, 1, 0.36, 1)";
        card.style.transform = "translateY(0)";
        backdropEl.style.transition = "opacity 0.2s ease";
        backdropEl.style.opacity = "1";
        setTimeout(() => {
          card.style.animation = "";
          resetStyles();
        }, 210);
      }
      currentDy = 0;
    };

    card.addEventListener("touchend", finishDrag, { passive: true });
    card.addEventListener("touchcancel", finishDrag, { passive: true });
  }

  function renderMobileActiveFilters() {
    const bar = $("mobileActiveFilters");
    if (!bar) return;
    const pills = [];
    if (state.selectedScenes.size > 0) {
      pills.push({
        key: "scene",
        label: `场景：${Array.from(state.selectedScenes).map((s) => SCENE_LABELS[s] || s).join("、")}`
      });
    }
    const df = $("dateFrom") ? $("dateFrom").value : "";
    const dt = $("dateTo") ? $("dateTo").value : "";
    if (df || dt) {
      const rangeText = df && dt ? `${df} ~ ${dt}` : (df ? `${df} 起` : `至 ${dt}`);
      pills.push({ key: "date", label: rangeText });
    }
    const bv = $("bvidFilter") ? $("bvidFilter").value.trim() : "";
    if (bv) {
      pills.push({ key: "bvid", label: bv });
    }
    const sortVal = $("sortFilter") ? $("sortFilter").value : "date_desc";
    if (sortVal && sortVal !== "date_desc") {
      pills.push({ key: "sort", label: SORT_SHORT_LABELS[sortVal] || sortVal });
    }
    const psVal = $("pageSizeFilter") ? $("pageSizeFilter").value : "20";
    if (psVal && psVal !== "20") {
      pills.push({ key: "pagesize", label: `每页 ${psVal} 条` });
    }
    if ($("fuzzyToggle") && !$("fuzzyToggle").checked) {
      pills.push({ key: "fuzzy", label: "严格字面" });
    }

    if (!pills.length) {
      bar.classList.add("hidden");
      bar.innerHTML = "";
      return;
    }

    bar.classList.remove("hidden");
    const chipsHtml = pills.map((p) => `
      <button type="button" class="active-filter-chip" data-clear-filter="${p.key}">
        <span>${esc(p.label)}</span>
        <span class="active-filter-x" aria-hidden="true">×</span>
      </button>
    `).join("");
    const clearAllHtml = pills.length >= 2
      ? `<button type="button" class="active-filter-clear-all" data-clear-filter="all">清空</button>`
      : "";
    bar.innerHTML = chipsHtml + clearAllHtml;

    bar.querySelectorAll("[data-clear-filter]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const key = btn.dataset.clearFilter;
        if (key === "all") {
          state.selectedScenes.clear();
          if ($("dateFrom")) $("dateFrom").value = "";
          if ($("dateTo")) $("dateTo").value = "";
          if ($("bvidFilter")) $("bvidFilter").value = "";
          if ($("sortFilter")) $("sortFilter").value = "date_desc";
          if ($("pageSizeFilter")) $("pageSizeFilter").value = "20";
          if ($("fuzzyToggle")) $("fuzzyToggle").checked = true;
          renderSceneChips();
        } else if (key === "scene") {
          state.selectedScenes.clear();
          renderSceneChips();
        } else if (key === "date") {
          if ($("dateFrom")) $("dateFrom").value = "";
          if ($("dateTo")) $("dateTo").value = "";
        } else if (key === "bvid") {
          if ($("bvidFilter")) $("bvidFilter").value = "";
        } else if (key === "sort") {
          if ($("sortFilter")) $("sortFilter").value = "date_desc";
        } else if (key === "pagesize") {
          if ($("pageSizeFilter")) $("pageSizeFilter").value = "20";
        } else if (key === "fuzzy") {
          if ($("fuzzyToggle")) $("fuzzyToggle").checked = true;
        }
        updateMobileFilterBadge();
        if (hasActiveQueryCondition()) {
          runSearch(1, false);
        } else {
          showLandingMode();
        }
      });
    });
  }

  function updateMobileFilterBadge() {
    const toggleBtn = $("mobileFilterToggle");
    const badgeEl = $("mobileFilterBadge");
    const resetBtn = $("mobileResetBtn");
    const quickResetBtn = $("mobileQuickResetBtn");
    let advCount = 0;
    if (state.selectedScenes.size > 0) advCount += 1;
    if (($("dateFrom") && $("dateFrom").value) || ($("dateTo") && $("dateTo").value)) advCount += 1;
    if ($("bvidFilter") && $("bvidFilter").value.trim()) advCount += 1;
    if ($("sortFilter") && $("sortFilter").value !== "date_desc") advCount += 1;
    if ($("pageSizeFilter") && $("pageSizeFilter").value !== "20") advCount += 1;
    if ($("fuzzyToggle") && !$("fuzzyToggle").checked) advCount += 1;

    if (badgeEl) {
      badgeEl.textContent = String(advCount);
      badgeEl.classList.toggle("hidden", advCount === 0);
    }
    if (toggleBtn) {
      toggleBtn.classList.toggle("has-active", advCount > 0);
    }
    const hasAny = Boolean(
      ($("qInput") && $("qInput").value.trim()) ||
      advCount > 0 ||
      state.selectedUps.size > 0 ||
      state.selectedSpeakers.size > 0
    );
    if (resetBtn) {
      resetBtn.classList.toggle("has-active", hasAny);
    }
    if (quickResetBtn) {
      quickResetBtn.classList.toggle("has-active", hasAny);
    }
    renderMobileActiveFilters();
    updateDesktopSidebarState();
  }

  function updateDesktopSidebarState() {
    const badgeEl = $("desktopFilterCountBadge");
    const expandBadgeEl = $("desktopExpandCountBadge");
    const clearBtn = $("desktopClearFiltersBtn");
    const summaryEl = $("desktopCollapsedSummary");

    const parts = [];
    let filterCount = 0;

    if (state.selectedUps.size > 0) {
      filterCount += 1;
      parts.push(`直播间：${Array.from(state.selectedUps).join("、")}`);
    }
    if (state.selectedSpeakers.size > 0) {
      filterCount += 1;
      parts.push(`发言人：${Array.from(state.selectedSpeakers).join("、")}`);
    }
    if (state.selectedScenes.size > 0) {
      filterCount += 1;
      parts.push(`场景：${Array.from(state.selectedScenes).map((s) => SCENE_LABELS[s] || s).join("、")}`);
    }
    const df = $("dateFrom") ? $("dateFrom").value : "";
    const dt = $("dateTo") ? $("dateTo").value : "";
    if (df || dt) {
      filterCount += 1;
      parts.push(df && dt ? `${df} ~ ${dt}` : (df ? `${df} 起` : `至 ${dt}`));
    }
    const bv = $("bvidFilter") ? $("bvidFilter").value.trim() : "";
    if (bv) {
      filterCount += 1;
      parts.push(bv);
    }
    const sortVal = $("sortFilter") ? $("sortFilter").value : "date_desc";
    if (sortVal && sortVal !== "date_desc") {
      filterCount += 1;
      parts.push(SORT_SHORT_LABELS[sortVal] || sortVal);
    }
    const psVal = $("pageSizeFilter") ? $("pageSizeFilter").value : "20";
    if (psVal && psVal !== "20") {
      filterCount += 1;
      parts.push(`每页 ${psVal} 条`);
    }
    if ($("fuzzyToggle") && !$("fuzzyToggle").checked) {
      filterCount += 1;
      parts.push("严格字面");
    }

    [badgeEl, expandBadgeEl].forEach((el) => {
      if (!el) return;
      el.textContent = String(filterCount);
      el.classList.toggle("hidden", filterCount === 0);
    });
    if (clearBtn) {
      clearBtn.classList.toggle("hidden", filterCount === 0);
    }
    if (summaryEl) {
      const q = $("qInput") ? $("qInput").value.trim() : "";
      const summaryItems = [];
      if (q) summaryItems.push(`关键词「${q}」`);
      if (parts.length) summaryItems.push(...parts);
      summaryEl.textContent = summaryItems.length ? summaryItems.join(" · ") : "未设置额外筛选条件";
    }
  }

  function clearDesktopFiltersOnly() {
    if ($("dateFrom")) $("dateFrom").value = "";
    if ($("dateTo")) $("dateTo").value = "";
    if ($("bvidFilter")) $("bvidFilter").value = "";
    if ($("sortFilter")) $("sortFilter").value = "date_desc";
    if ($("pageSizeFilter")) $("pageSizeFilter").value = "20";
    if ($("fuzzyToggle")) $("fuzzyToggle").checked = true;
    state.prevSearchState = null;
    state.activeSessionMeta = null;
    state.selectedUps.clear();
    state.selectedSpeakers.clear();
    state.selectedScenes.clear();
    applyThemeAccent();
    renderMemberChips();
    renderSpeakerChips();
    renderSceneChips();
    updateMobileFilterBadge();
    if (hasActiveQueryCondition()) {
      runSearch(1, false);
    } else {
      showLandingMode();
    }
  }

  function setMobileFiltersOpen(open, immediate) {
    const sheet = $("mobileFilterSheet");
    const btn = $("mobileFilterToggle");
    if (!sheet || !btn) return;
    const isOpen = Boolean(open);
    clearTimeout(sheet._closeTimer);
    if (isOpen) {
      sheet.classList.remove("is-closing");
      sheet.classList.add("is-open");
      if (isMobileViewport()) {
        sheet.setAttribute("role", "dialog");
        sheet.setAttribute("aria-modal", "true");
      }
      btn.setAttribute("aria-expanded", "true");
      syncModalBodyLock();
      return;
    }
    btn.setAttribute("aria-expanded", "false");
    if (!sheet.classList.contains("is-open")) {
      sheet.classList.remove("is-closing");
      sheet.removeAttribute("role");
      sheet.removeAttribute("aria-modal");
      syncModalBodyLock();
      return;
    }
    const reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (immediate || !isMobileViewport() || reduced) {
      sheet.classList.remove("is-open", "is-closing");
      sheet.removeAttribute("role");
      sheet.removeAttribute("aria-modal");
      syncModalBodyLock();
      return;
    }
    sheet.classList.add("is-closing");
    syncModalBodyLock();
    sheet._closeTimer = setTimeout(() => {
      sheet.classList.remove("is-open", "is-closing");
      sheet.removeAttribute("role");
      sheet.removeAttribute("aria-modal");
      syncModalBodyLock();
    }, 160);
  }

  function toggleSpeaker(speakerName) {
    if (!speakerName) {
      state.selectedSpeakers.clear();
    } else {
      if (state.selectedSpeakers.has(speakerName)) {
        state.selectedSpeakers.delete(speakerName);
      } else {
        state.selectedSpeakers.add(speakerName);
      }
      const totalMembers = getAllMembers().length || 6;
      if (state.selectedSpeakers.size >= totalMembers) {
        state.selectedSpeakers.clear();
      }
    }
    applyThemeAccent();
    renderSpeakerChips(speakerName);
    updateMobileFilterBadge();
    if (hasActiveQueryCondition()) {
      runSearch(1, false);
    }
  }

  function toggleScene(sceneKey) {
    if (!sceneKey) {
      state.selectedScenes.clear();
    } else if (state.selectedScenes.has(sceneKey)) {
      state.selectedScenes.delete(sceneKey);
    } else {
      state.selectedScenes.add(sceneKey);
    }
    renderSceneChips();
    updateMobileFilterBadge();
    if (hasActiveQueryCondition()) {
      runSearch(1, false);
    }
  }

  function formatLocalDateTime(isoStr) {
    if (!isoStr) return "";
    const d = new Date(isoStr);
    if (Number.isNaN(d.getTime())) return String(isoStr);
    const pad = (n) => String(n).padStart(2, "0");
    return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
  }

  function renderAnnouncements(items) {
    const card = $("announcementCard");
    const listEl = $("announcementList");
    const metaEl = $("announcementMeta");
    const toggleBtn = $("announcementToggle");
    if (!card || !listEl) return;

    const list = Array.isArray(items) ? items : [];
    if (!list.length) {
      card.classList.add("hidden");
      listEl.innerHTML = "";
      return;
    }

    card.classList.remove("hidden");
    const previewCount = isMobileViewport() ? 1 : 3;
    const expanded = state.announcementsExpanded;
    card.classList.toggle("is-expanded", expanded);
    const visible = expanded ? list : list.slice(0, previewCount);

    if (metaEl) {
      metaEl.textContent = list.length > 1 ? `共 ${list.length} 条动态` : (list[0].date || "");
    }

    listEl.innerHTML = visible.map((it) => {
      const level = ["info", "change", "warn", "danger", "purple", "pink", "teal", "gray"].includes(it.level) ? it.level : "info";
      const tag = esc(it.tag || "公告");
      const dateHtml = it.date ? `<span class="announcement-date">${esc(it.date)}</span>` : "";
      return `
        <li class="announcement-item">
          <span class="announcement-tag tag-${level}">${tag}</span>
          <span class="announcement-text">${esc(it.content)}</span>
          ${dateHtml}
        </li>
      `;
    }).join("");

    if (toggleBtn) {
      if (list.length > previewCount) {
        toggleBtn.classList.remove("hidden");
        toggleBtn.textContent = expanded ? "收起较早公告" : `展开全部 ${list.length} 条公告`;
      } else {
        toggleBtn.classList.add("hidden");
      }
    }
  }

  function renderVisitorMetrics(v) {
    const el = $("footerVisitorStats");
    if (!el) return;
    if (!v || (Number(v.total_uv || 0) <= 0 && Number(v.total_pv || 0) <= 0 && Number(v.total_searches || 0) <= 0)) {
      el.classList.add("hidden");
      return;
    }
    el.classList.remove("hidden");
    const parts = [
      `<span class="footer-metric-item">累计访客 <strong>${formatNumber(v.total_uv)}</strong> 人（今日 <strong>${formatNumber(v.today_uv)}</strong>）</span>`,
      `<span class="footer-metric-item">累计访问 <strong>${formatNumber(v.total_pv)}</strong> 次</span>`,
    ];
    if (Number(v.total_searches || 0) > 0) {
      const todaySearch = Number(v.today_searches || 0) > 0
        ? `（今日 <strong>${formatNumber(v.today_searches)}</strong>）`
        : "";
      parts.push(`<span class="footer-metric-item">累计检索 <strong>${formatNumber(v.total_searches)}</strong> 次${todaySearch}</span>`);
    }
    el.innerHTML =
      `<span class="footer-metrics-dot" aria-hidden="true"></span>` +
      `<span class="footer-metrics-list">${parts.join('<span class="footer-metric-sep" aria-hidden="true">·</span>')}</span>`;
  }

  function formatDbSize(mbVal) {
    const mb = Number(mbVal);
    if (!Number.isFinite(mb) || mb <= 0) return "";
    if (mb >= 1024) return `${(mb / 1024).toFixed(2)} GB`;
    return `${mb.toFixed(1)} MB`;
  }

  function formatCompactWan(n) {
    const num = Number(n || 0);
    if (num >= 10000) {
      const wan = num / 10000;
      return `${wan >= 100 ? wan.toFixed(0) : wan.toFixed(1)}万`;
    }
    return formatNumber(num);
  }

  function renderLandingStatsAndCards() {
    const st = state.stats;
    if (st) {
      $("statTotalLines").textContent = formatNumber(st.subtitles_total);
      const dbSizeEl = $("statDbSize");
      if (dbSizeEl) {
        const sz = formatDbSize(st.db_size_mb);
        dbSizeEl.textContent = sz ? `数据库大小：${sz}` : "";
      }
      $("statTotalParts").textContent = `${formatNumber(st.video_parts_ok)} 个分P`;
      const sessionsEl = $("statTotalSessions");
      if (sessionsEl) {
        const sess = Number(st.video_sessions_ok || 0);
        sessionsEl.textContent = sess > 0 ? `共 ${formatNumber(sess)} 场直播` : "";
      }
      $("statDateRange").textContent = st.date_min && st.date_max
        ? `${st.date_min} ~ ${st.date_max}`
        : "—";

      const latestEl = $("statLatestVideo");
      if (latestEl) {
        const lv = st.latest_video;
        if (lv && lv.bvid) {
          const t = getTheme(lv.up_name);
          const cleanTitle = (lv.title || lv.bvid).replace(/^【直播回放】\s*/, "");
          const partSuffix = lv.page && lv.page > 1 ? ` · P${lv.page}` : "";
          const fullTitle = `${lv.up_name ? `[${lv.up_name}] ` : ""}${lv.title || lv.bvid}${partSuffix}`;
          const upHtml = lv.up_name
            ? `<span class="stat-latest-up" style="--latest-ink:${t.ink};">[${esc(lv.up_name)}]</span>`
            : "";
          const href = esc(lv.video_url || `https://www.bilibili.com/video/${lv.bvid}/`);
          latestEl.innerHTML =
            `<span class="stat-latest-label">最新录播：</span>` +
            `<a href="${href}" target="_blank" rel="noopener noreferrer" title="${esc(fullTitle)}">` +
            `${upHtml}${esc(cleanTitle)}${esc(partSuffix)}</a>`;
        } else {
          latestEl.innerHTML = "";
        }
      }

      const updatedEl = $("statUpdatedAt");
      if (updatedEl) {
        const ts = formatLocalDateTime(st.latest_updated_at);
        updatedEl.textContent = ts ? `数据库同步时间：${ts}` : "";
      }

      renderAnnouncements(st.announcements);
      renderVisitorMetrics(st.visitors);
    }

    const byUpMap = {};
    if (st && st.by_up) {
      st.by_up.forEach((row) => { byUpMap[row.up_name] = row; });
    }

    const members = getVisibleMembers();
    const gridMore = $("memberGridMoreToggle");
    if (gridMore) gridMore.checked = state.showMoreMembers;
    const sheetMore = $("sheetMoreMembersToggle");
    if (sheetMore) sheetMore.checked = state.showMoreMembers;

    $("memberGrid").innerHTML = members.map((m) => {
      const t = getTheme(m.up_name);
      const color = isDarkMode() ? t.color : (m.color || t.color);
      const stat = byUpMap[m.up_name];
      const partsText = stat ? `${formatNumber(stat.ok_parts)} 个分P` : "—";
      const linesText = stat ? `${formatNumber(stat.subtitle_lines)} 条字幕` : "—";
      const linesShort = stat ? `${formatCompactWan(stat.subtitle_lines)}条` : "—";
      const lv = stat && stat.latest_video && stat.latest_video.bvid ? stat.latest_video : null;
      let latestHtml = "";
      if (lv) {
        const cleanTitle = (lv.title || lv.bvid).replace(/^【直播回放】\s*/, "");
        const partSuffix = lv.page && lv.page > 1 ? ` · P${lv.page}` : "";
        const fullTitle = `最新录播：${lv.title || lv.bvid}${partSuffix}`;
        const href = esc(lv.video_url || `https://www.bilibili.com/video/${lv.bvid}/`);
        latestHtml = `
          <div class="member-card-latest">
            <span class="member-latest-tag">最新</span>
            <a class="member-latest-link" href="${href}" target="_blank" rel="noopener noreferrer" title="${esc(fullTitle)}">${esc(cleanTitle)}${esc(partSuffix)}</a>
          </div>
        `;
      }
      return `
        <div class="member-card" role="button" tabindex="0" data-up="${esc(m.up_name)}"
          style="--m-color:${color};--m-bg:${t.bg};--m-ink:${t.ink};">
          <div class="member-card-top">
            <div class="member-id">
              <span class="member-avatar">${esc(m.up_name.slice(0, 1))}</span>
              <div style="min-width:0;">
                <div class="member-name">${esc(m.up_name)}</div>
                <div class="member-official">${esc(m.official_name || t.official)}</div>
                <div class="member-mobile-count">${esc(linesShort)}</div>
              </div>
            </div>
            <span class="fan-pill">${esc(m.fan_name || t.fan)}</span>
          </div>
          <div class="member-card-stats">
            <span>${partsText}</span>
            <span>${linesText}</span>
          </div>
          ${latestHtml}
        </div>
      `;
    }).join("");

    $("memberGrid").querySelectorAll(".member-card").forEach((card) => {
      card.addEventListener("click", (e) => {
        if (e.target && e.target.closest && e.target.closest("a")) return;
        toggleMember(card.dataset.up || "", true, true);
        window.scrollTo({ top: 0, behavior: "smooth" });
      });
      card.addEventListener("keydown", (e) => {
        if (e.target && e.target.closest && e.target.closest("a")) return;
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          toggleMember(card.dataset.up || "", true, true);
          window.scrollTo({ top: 0, behavior: "smooth" });
        }
      });
    });

    const hotList = CFG.HOT_KEYWORDS || [];
    $("hotTags").innerHTML = hotList.map((kw) => (
      `<button type="button" class="hot-tag" data-kw="${esc(kw)}">${esc(kw)}</button>`
    )).join("");
    $("hotTags").querySelectorAll(".hot-tag").forEach((tag) => {
      tag.addEventListener("click", () => {
        triggerHotKeywordSearch(tag.dataset.kw || "");
      });
    });
  }

  function triggerHotKeywordSearch(kw) {
    const clean = String(kw || "").trim();
    if (!clean) return;
    if (isMobileViewport()) setMobileFiltersOpen(false);
    $("qInput").value = clean;
    syncClearBtn();
    runSearch(1, isMobileViewport());
  }

  function buildPageNumbers(current, total) {
    const compact = isMobileViewport();
    const maxFull = compact ? 5 : 7;
    if (total <= maxFull) {
      return Array.from({ length: total }, (_, i) => i + 1);
    }
    const spread = compact ? 1 : 2;
    const pages = [1];
    let left = Math.max(2, current - spread);
    let right = Math.min(total - 1, current + spread);
    if (current <= spread + 1) right = Math.min(total - 1, spread * 2 + 1);
    if (current >= total - spread) left = Math.max(2, total - spread * 2);
    if (left > 2) pages.push("...");
    for (let i = left; i <= right; i++) pages.push(i);
    if (right < total - 1) pages.push("...");
    pages.push(total);
    return pages;
  }

  function renderPager(containerId, position) {
    const el = $(containerId);
    if (!el) return;
    if (state.totalPages <= 1) {
      el.classList.add("hidden");
      el.innerHTML = "";
      return;
    }
    el.classList.remove("hidden");
    const cur = state.currentPage;
    if (position === "top") {
      el.classList.toggle("pager-top-page1", cur <= 1);
    }
    const total = state.totalPages;
    const nums = buildPageNumbers(cur, total);

    const numButtons = nums.map((item) => {
      if (item === "...") {
        return `<span class="page-ellipsis">…</span>`;
      }
      const active = item === cur ? "active" : "";
      return `<button type="button" class="page-btn ${active}" data-page="${item}">${item}</button>`;
    }).join("");

    el.innerHTML = `
      <div class="pager-nav">
        <button type="button" class="page-btn pager-edge-btn" data-page="1" ${cur <= 1 ? "disabled" : ""}>首页</button>
        <button type="button" class="page-btn" data-page="${cur - 1}" ${cur <= 1 ? "disabled" : ""}>上一页</button>
        ${numButtons}
        <button type="button" class="page-btn" data-page="${cur + 1}" ${cur >= total ? "disabled" : ""}>下一页</button>
        <button type="button" class="page-btn pager-edge-btn" data-page="${total}" ${cur >= total ? "disabled" : ""}>末页</button>
      </div>
      <div class="pager-jump">
        <span>跳至</span>
        <input type="number" min="1" max="${total}" value="${cur}" aria-label="跳转页码" class="jump-input" />
        <span>/ ${formatNumber(total)} 页</span>
        <button type="button" class="page-btn jump-go">跳转</button>
      </div>
    `;

    el.querySelectorAll("button[data-page]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = parseInt(btn.dataset.page, 10);
        if (!Number.isNaN(target) && target >= 1 && target <= total && target !== cur) {
          runSearch(target, position === "bottom");
        }
      });
    });

    const jInput = el.querySelector(".jump-input");
    const jGo = el.querySelector(".jump-go");
    const triggerJump = () => {
      const val = parseInt(jInput.value, 10);
      if (!Number.isNaN(val)) {
        const clamped = Math.max(1, Math.min(total, val));
        runSearch(clamped, position === "bottom");
      }
    };
    jGo.addEventListener("click", triggerJump);
    jInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") triggerJump();
    });
  }

  async function runSearch(page, scrollToResults) {
    if (!hasActiveQueryCondition()) {
      showLandingMode();
      return;
    }

    state.pageLimit = parseInt($("pageSizeFilter").value || "20", 10);
    const targetPage = Math.max(1, page || 1);
    const offset = (targetPage - 1) * state.pageLimit;
    const q = $("qInput").value.trim();

    const params = new URLSearchParams();
    if (q) params.set("q", q);
    if (state.selectedUps.size > 0) {
      params.set("up_name", Array.from(state.selectedUps).join(","));
    }
    if (state.selectedSpeakers.size > 0) {
      params.set("speaker", Array.from(state.selectedSpeakers).join(","));
    }
    if (state.selectedScenes.size > 0) {
      params.set("scene_type", Array.from(state.selectedScenes).join(","));
    }
    const df = $("dateFrom").value;
    const dt = $("dateTo").value;
    const bv = $("bvidFilter").value.trim();
    const sort = $("sortFilter").value;
    const fuzzy = $("fuzzyToggle").checked;

    if (df) params.set("date_from", df);
    if (dt) params.set("date_to", dt);
    if (bv) {
      params.set("bvid", bv);
      if (bv.toUpperCase() !== state.sessionOutlineBvid.toUpperCase()) {
        state.sessionActivePart = null;
        state.sessionJumpSec = null;
      }
      if (state.sessionActivePart) {
        params.set("page", String(state.sessionActivePart));
      }
      if (state.sessionJumpSec != null) {
        params.set("start_sec", String(state.sessionJumpSec));
      }
      ensureSessionOutline(bv);
    } else {
      clearSessionOutlineState();
    }
    params.set("sort", sort);
    params.set("fuzzy", fuzzy ? "true" : "false");
    params.set("limit", String(state.pageLimit));
    params.set("offset", String(offset));

    showResultsMode();
    $("hitList").innerHTML = `<div class="state-box"><span class="state-box-loading"><span class="loading-dot" aria-hidden="true"></span><span>正在检索语料库…</span></span></div>`;
    $("pagerTop").classList.add("hidden");
    $("pagerBottom").classList.add("hidden");

    try {
      const t0 = performance.now();
      const resp = await fetchProtectedApi(`${API_BASE}/api/v1/search?${params.toString()}`);
      if (!resp.ok) {
        throw await buildFriendlyApiError(resp, "检索暂时失败，请稍后重试。");
      }
      const data = await resp.json();
      const elapsedMs = Math.round(performance.now() - t0);

      const p = data.pagination || {};
      state.totalHits = p.total || 0;
      state.currentPage = p.page || targetPage;
      const rawTotalPages = p.total_pages || (state.totalHits > 0 ? Math.ceil(state.totalHits / state.pageLimit) : 0);
      const isCapped = Boolean(p.capped && p.max_page);
      state.totalPages = isCapped ? Math.min(rawTotalPages, p.max_page) : rawTotalPages;

      const startIdx = state.totalHits === 0 ? 0 : offset + 1;
      const endIdx = offset + (data.items ? data.items.length : 0);
      const scopeParts = [];
      if (state.selectedUps.size > 0) scopeParts.push(`直播间: ${Array.from(state.selectedUps).join("、")}`);
      if (state.selectedSpeakers.size > 0) scopeParts.push(`发言人: ${Array.from(state.selectedSpeakers).join("、")}`);
      const scopePrefix = scopeParts.length ? `【${scopeParts.join(" · ")}】` : "";
      const capHint = isCapped ? ` · 最多可翻前 ${formatNumber(state.totalPages)} 页，建议补充条件缩小范围` : "";
      const desktopSummary = `${scopePrefix}共命中 ${formatNumber(state.totalHits)} 条字幕（第 ${state.currentPage} / ${Math.max(1, state.totalPages)} 页，显示 ${formatNumber(startIdx)}-${formatNumber(endIdx)}，耗时 ${elapsedMs}ms${capHint}）`;
      const mobileCapHint = isCapped ? ` · 限前${formatNumber(state.totalPages)}页` : "";
      const mobileSummary = `命中 ${formatNumber(state.totalHits)} 条 · 第 ${state.currentPage}/${Math.max(1, state.totalPages)} 页${mobileCapHint}`;
      $("resultSummaryText").innerHTML =
        `<span class="label-desktop">${esc(desktopSummary)}</span>` +
        `<span class="label-mobile">${esc(mobileSummary)}</span>`;

      const expEl = $("expandedHint");
      const expEntries = Object.entries(data.fuzzy_expanded || {});
      if (expEntries.length) {
        expEl.textContent = "已同音扩展：" + expEntries.map(([k, v]) => `${k} → ${v.join(" / ")}`).join("；");
        expEl.classList.remove("hidden");
      } else {
        expEl.classList.add("hidden");
      }

      renderSessionModeBar(bv, data.items || [], data.redirected_from || null);

      if (!data.items || !data.items.length) {
        state.currentItems = [];
        syncExportUI();
        const canReportNoResult = Boolean(state.feedback.enabled && q);
        const dmUrl = getAuthorBilibiliUrl();
        const noResultFeedbackHtml = canReportNoResult
          ? `
            <div class="empty-feedback-box">
              <div class="empty-feedback-text">
                <div>如果你确信这句话说过但无匹配结果，可以<button type="button" class="empty-feedback-btn" id="noResultFeedbackBtn">点击反馈</button></div>
                <div>站长将根据你的反馈筛查并修正结果~</div>
                <div class="empty-feedback-dm">本站为个人备案，按规定不能开放留言、评论、回复等互动功能，因此无法在站内展示处理进度或直接回复你；如果想跟进处理结果，欢迎<a class="feedback-dm-link" href="${esc(dmUrl)}" target="_blank" rel="noopener noreferrer">B站私信站长</a>~</div>
              </div>
              <div class="empty-feedback-status" id="noResultFeedbackStatus" role="status"></div>
            </div>
          `
          : "";
        $("hitList").innerHTML = `
          <div class="state-box">
            <div>没有找到匹配的字幕条目。可以尝试缩短关键词、开启“同音/别称模糊扩展”或切换至“全部直播间”与“全部发言人”。</div>
            ${noResultFeedbackHtml}
          </div>
        `;
        if (canReportNoResult) {
          const btn = $("noResultFeedbackBtn");
          const statusEl = $("noResultFeedbackStatus");
          if (btn) {
            const noResultPayload = {
              search_query: q,
              up_name: state.selectedUps.size > 0 ? Array.from(state.selectedUps).join(",") : "",
              speaker: state.selectedSpeakers.size > 0 ? Array.from(state.selectedSpeakers).join(",") : "",
              scene_type: state.selectedScenes.size > 0 ? Array.from(state.selectedScenes).join(",") : "",
              date_from: df || "",
              date_to: dt || "",
              bvid: bv || "",
              fuzzy: Boolean(fuzzy)
            };
            btn.addEventListener("click", () => {
              submitNoResultFeedback(noResultPayload, btn, statusEl);
            });
          }
        }
        return;
      }

      state.currentItems = data.items;
      state.lastSearchQuery = q;
      state.lastFuzzyExpanded = data.fuzzy_expanded || null;
      renderHitsContainer();

      syncExportUI();
      renderPager("pagerTop", "top");
      renderPager("pagerBottom", "bottom");

      if (scrollToResults) {
        const sec = $("resultsSection");
        const offsetY = isDesktopSidebarViewport() ? 92 : 76;
        const topY = sec.getBoundingClientRect().top + window.scrollY - offsetY;
        window.scrollTo({ top: Math.max(0, topY), behavior: "smooth" });
      } else if (isDesktopSidebarViewport() && targetPage === 1 && window.scrollY > 140) {
        window.scrollTo({ top: 0, behavior: "smooth" });
      }
    } catch (err) {
      state.currentItems = [];
      syncExportUI();
      const status = Number(err && err.status) || 0;
      const code = String((err && err.code) || "");
      let actionHtml = "";
      if (code === "session_expired" || status === 403) {
        actionHtml = ` <button type="button" class="empty-feedback-btn" id="errReloadBtn">刷新页面</button>`;
      } else if (status === 429 || status === 502 || status === 503 || status === 504 || status === 0) {
        actionHtml = ` <button type="button" class="empty-feedback-btn" id="errRetryBtn">稍后重试</button>`;
      }
      $("hitList").innerHTML = `<div class="state-box"><div>检索提示：${esc((err && err.message) || "网络或服务暂时异常，请稍后重试。")}${actionHtml}</div></div>`;
      const reloadBtn = $("errReloadBtn");
      if (reloadBtn) reloadBtn.addEventListener("click", () => window.location.reload());
      const retryBtn = $("errRetryBtn");
      if (retryBtn) retryBtn.addEventListener("click", () => doSearch(targetPage, { scrollToResults: false }));
    }
  }

  function isSessionCompactActive() {
    const bv = $("bvidFilter") ? $("bvidFilter").value.trim() : "";
    return Boolean(bv && state.sessionViewMode === "compact" && window.ZhijiangSessionOverview);
  }

  function renderHitsContainer() {
    const items = state.currentItems || [];
    if (!items.length) return;
    const bv = $("bvidFilter") ? $("bvidFilter").value.trim() : "";
    const q = state.lastSearchQuery || "";
    const fuzzyExpanded = state.lastFuzzyExpanded || null;

    if (bv && state.sessionViewMode === "compact" && window.ZhijiangSessionOverview) {
      const outlineParts = (state.sessionOutline && Array.isArray(state.sessionOutline.parts))
        ? state.sessionOutline.parts
        : [];
      window.ZhijiangSessionOverview.renderCompactTranscript($("hitList"), items, {
        q,
        fuzzyExpanded,
        exportMode: state.exportMode && !isMobileViewport(),
        exportSelected: state.exportSelected,
        multiPart: outlineParts.length > 1,
        activePart: state.sessionActivePart,
        getTheme,
        highlightText,
        buildJumpLinks,
        copyTextSafe,
        onToggleExportItem: (subId) => toggleExportItem(subId),
        onOpenInCardView: (subId) => openSubtitleInCardView(subId)
      });
      return;
    }

    renderCardHitsList(items, q, fuzzyExpanded, bv);
  }

  function openSubtitleInCardView(subId) {
    state.sessionViewMode = "cards";
    syncSessionOutlinePanel();
    if (state.currentItems.length) {
      renderHitsContainer();
      syncExportUI();
    }
    const card = document.querySelector(`.hit-card[data-sub-id="${Number(subId)}"]`);
    if (card) {
      card.scrollIntoView({ behavior: "smooth", block: "center" });
      card.classList.remove("is-jump-highlight");
      void card.offsetWidth;
      card.classList.add("is-jump-highlight");
      setTimeout(() => card.classList.remove("is-jump-highlight"), 2500);
    }
  }

  function openSubtitleInOverview(subId) {
    state.sessionViewMode = "compact";
    syncSessionOutlinePanel();
    if (state.currentItems.length) {
      renderHitsContainer();
      syncExportUI();
    }
    const row = document.querySelector(`.tr-row[data-sub-id="${Number(subId)}"]`);
    if (row) {
      row.scrollIntoView({ behavior: "smooth", block: "center" });
      row.classList.remove("is-jump-highlight");
      void row.offsetWidth;
      row.classList.add("is-jump-highlight");
      setTimeout(() => row.classList.remove("is-jump-highlight"), 2500);
    }
  }

  function renderCardHitsList(items, q, fuzzyExpanded, bv) {
      const data = { items, fuzzy_expanded: fuzzyExpanded };
      $("hitList").innerHTML = items.map((it, idx) => {
        const t = getTheme(it.up_name);
        const sceneName = SCENE_LABELS[it.scene_type] || it.scene_type;
        let speakerBadge = "";
        if (it.speaker_name) {
          const pct = Math.round(Number(it.speaker_conf || 0) * 100);
          if (it.speaker_name === "其他/原声") {
            speakerBadge = `<span class="badge badge-speaker-other" title="声纹判定为非本库 6 位成员人声（如电影/动画/游戏原声或嘉宾）"><span class="label-desktop">声纹: 其他/原声</span><span class="label-mobile">原声/其他</span></span>`;
          } else if (it.speaker_name === it.up_name) {
            speakerBadge = `<span class="badge badge-speaker-ok badge-speaker-redundant" title="声纹确认本人发言（置信度 ${pct}%）">发言: ${esc(it.speaker_name)} ✓</span>`;
          } else {
            const firstSp = String(it.speaker_name).split("+")[0];
            const st = getTheme(firstSp);
            speakerBadge = `<span class="badge badge-speaker" style="--sp-color:${st.color};--sp-bg:${st.bg};--sp-ink:${st.ink};" title="声纹识别实际发言人（置信度 ${pct}%）"><span class="label-desktop">发言: </span>${esc(it.speaker_name)}</span>`;
          }
        } else if (it.scene_type === "solo") {
          speakerBadge = `<span class="badge badge-speaker-solo badge-speaker-redundant" title="单播场次默认发言人为直播间本人">发言: ${esc(it.up_name)} (单播默认)</span>`;
        }
        const isUnattributedRoom = !it.up_name || it.up_name === "A-SOUL" || it.up_name === "unknown" || it.up_name === "未知";
        const roomLabel = isUnattributedRoom ? "未区分直播间" : `${it.up_name}直播间`;
        const roomLabelMobile = isUnattributedRoom ? "未区分" : it.up_name;
        const roomTitle = isUnattributedRoom
          ? "第三方归档录播，未区分具体所属直播间（任意直播间筛选下均可搜到）"
          : "录播所属直播间";
        let sourceBadge = "";
        let asrNoticeHtml = "";
        if (it.asr_tier === "fused") {
          const tip = it.source_tip || "本场次由 Qwen3-ASR v2（口语主轨）与 B 站官方 AI 字幕（补漏与中文演唱）互补融合精修而成";
          const label = it.source_label || "源：Qwen3 + 官方融合";
          sourceBadge = `
            <span class="badge badge-source badge-source-fused" tabindex="0" role="button" aria-label="${esc(label)}">
              <span class="label-desktop">${esc(label)}</span><span class="label-mobile">融合字幕</span>
              <span class="source-popover" role="tooltip">${esc(tip)}</span>
            </span>`;
        } else if (it.is_asr && it.asr_tier === "new") {
          const tip = it.source_tip || it.asr_notice || "本场次暂缺 B 站官方字幕，当前由本地 ASR（自动语音识别 · Qwen3 v2 精修版）补录，后续 B 站生成官方字幕后将自动融合升级；如发现少量口语误差，欢迎结合原片核对或点击反馈";
          const label = it.source_label || "源：本地ASR语音识别（Qwen3 v2）";
          sourceBadge = `
            <span class="badge badge-source badge-asr-new" tabindex="0" role="button" aria-label="${esc(label)}">
              <span class="label-desktop">${esc(label)}</span><span class="label-mobile">ASR补录</span>
              <span class="source-popover" role="tooltip">${esc(tip)}</span>
            </span>`;
          asrNoticeHtml = `
            <div class="hit-asr-notice is-qwen3-v2">
              <span class="hit-asr-icon" aria-hidden="true">✦</span>
              <span>${esc(tip)}</span>
            </div>
          `;
        } else if (it.is_asr && it.asr_tier === "legacy_qwen3") {
          const tip = it.source_tip || it.asr_notice || "本场次暂缺 B 站官方字幕，由修复前的旧版 Qwen3-ASR 补录（存在漏句、吞尾字与识别偏差缺陷），正在排队用 Qwen3 v2 重录升级，请务必结合原片核对";
          const label = it.source_label || "源：旧版ASR（Qwen3待重录）";
          sourceBadge = `
            <span class="badge badge-source badge-asr-legacy-qwen3" tabindex="0" role="button" aria-label="${esc(label)}">
              <span class="label-desktop">${esc(label)}</span><span class="label-mobile">旧版ASR</span>
              <span class="source-popover" role="tooltip">${esc(tip)}</span>
            </span>`;
          asrNoticeHtml = `
            <div class="hit-asr-notice is-legacy-qwen3">
              <span class="hit-asr-icon" aria-hidden="true">⚠</span>
              <span>${esc(tip)}</span>
            </div>
          `;
        } else if (it.is_asr) {
          const tip = it.source_tip || it.asr_notice || "本场次暂缺 B 站官方字幕，当前由旧版 ASR（自动语音识别）技术补录，识别误差较大，建议结合原片核对";
          const label = it.source_label || "源：旧ASR语音识别";
          sourceBadge = `
            <span class="badge badge-source badge-asr-legacy" tabindex="0" role="button" aria-label="${esc(label)}">
              <span class="label-desktop">${esc(label)}</span><span class="label-mobile">旧ASR</span>
              <span class="source-popover" role="tooltip">${esc(tip)}</span>
            </span>`;
          asrNoticeHtml = `
            <div class="hit-asr-notice is-legacy">
              <span class="hit-asr-icon" aria-hidden="true">⚠</span>
              <span>${esc(tip)}</span>
            </div>
          `;
        } else {
          const tip = it.source_tip || "本场次字幕来源于 B 站官方自带 AI 字幕";
          const label = it.source_label || "源：B站官方AI字幕";
          sourceBadge = `
            <span class="badge badge-source badge-source-official" tabindex="0" role="button" aria-label="${esc(label)}">
              <span class="label-desktop">${esc(label)}</span><span class="label-mobile">官方字幕</span>
              <span class="source-popover" role="tooltip">${esc(tip)}</span>
            </span>`;
        }
        const links = buildJumpLinks(it);
        const alreadyInFullSession = Boolean(bv && bv.toUpperCase() === String(it.bvid || "").toUpperCase() && !q);
        const inSameSession = Boolean(bv && bv.toUpperCase() === String(it.bvid || "").toUpperCase() && window.ZhijiangSessionOverview);
        const sessionBtnHtml = alreadyInFullSession
          ? ""
          : `<button type="button" class="act-link session-btn"
              data-bvid="${esc(it.bvid)}" data-title="${esc(it.title || "")}" data-up="${esc(it.up_name || "")}" data-date="${esc(it.pub_date || "")}"
              title="查看本场直播全部字幕（清空关键词并锁定此 BV 号）">
              查本场
            </button>`;
        const backOverviewBtnHtml = inSameSession
          ? `<button type="button" class="act-link back-overview-btn" data-sub-id="${Number(it.id)}"
              title="切回「字幕一览」并定位到此句">
              <span class="label-desktop">回到一览</span><span class="label-mobile">回一览</span>
            </button>`
          : "";
        const isChecked = state.exportSelected.has(Number(it.id));
        return `
          <article class="hit-card${isChecked ? " is-selected" : ""}" data-sub-id="${Number(it.id)}" data-up="${esc(it.up_name)}" style="--m-color:${t.color};--m-bg:${t.bg};--m-ink:${t.ink};--i:${Math.min(idx, 6)};">
            <label class="hit-select-control" title="勾选此条用于本地导出 CSV">
              <input type="checkbox" name="export_select_${Number(it.id)}" class="hit-select-checkbox" data-select-id="${Number(it.id)}" autocomplete="off" ${isChecked ? "checked" : ""} aria-label="选择此条字幕用于导出" />
              <span class="hit-select-box" aria-hidden="true">
                <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round">
                  <polyline points="20 6 9 17 4 12"></polyline>
                </svg>
              </span>
              <span class="hit-select-text">${isChecked ? "已选" : "选择"}</span>
            </label>
            <div class="hit-meta">
              <div class="hit-meta-primary">
                <span class="badge badge-member" title="${esc(roomTitle)}">
                  <span class="color-dot" style="background:${t.color};"></span>
                  <span class="label-desktop">${esc(roomLabel)}</span>
                  <span class="label-mobile">${esc(roomLabelMobile)}</span>
                </span>
                ${speakerBadge}
                <span class="badge badge-time">${esc(it.start_hms)}<span class="label-desktop"> ~ ${esc(it.end_hms)}</span></span>
                <span class="hit-meta-date">${esc(it.pub_date)}</span>
              </div>
              <div class="hit-meta-secondary">
                <span class="badge badge-scene">${esc(sceneName)}</span>
                ${sourceBadge}
                <span class="hit-meta-bvid">${esc(it.bvid)} · P${it.page}</span>
                ${feedbackControlHtml(it)}
              </div>
            </div>
            <div class="hit-content">${highlightText(it.content, q, data.fuzzy_expanded)}</div>
            ${asrNoticeHtml}
            <div class="hit-foot">
              <div class="hit-title">${esc(it.title)}${it.part_title && it.part_title !== it.title ? " · " + esc(it.part_title) : ""}</div>
              <div class="hit-actions${alreadyInFullSession ? " in-session" : ""}">
                <button type="button" class="act-link ctx-btn"
                  data-id="${it.id}" data-bvid="${esc(it.bvid)}" data-page="${it.page}" data-start="${it.start_sec}">
                  <span class="label-desktop">前后上下文</span><span class="label-mobile">上下文</span>
                </button>
                ${sessionBtnHtml}
                ${backOverviewBtnHtml}
                <button type="button" class="act-link copy-btn" data-copy="${esc(links.copyUrl)}">
                  <span class="label-desktop">复制链接</span><span class="label-mobile">复制</span>
                </button>
                <button type="button" class="act-link share-card-btn" data-share-id="${it.id}" title="生成带成员应援色与扫码入口的高清台词分享卡片">
                  <span class="label-desktop">分享卡片</span><span class="label-mobile">分享图</span>
                </button>
                <a class="act-link act-web-link" href="${esc(links.href)}" target="_blank" rel="noopener noreferrer"
                  title="打开 B 站原视频，若播放器恢复历史进度可手动拖至 ${esc(it.start_hms)}">
                  B站原片 (${esc(links.shortHms)}) ↗
                </a>
                <a class="act-link act-app-link" href="${esc(links.appUrl)}"
                  title="直接唤起哔哩哔哩 App 打开该视频（如未自动定位进度可手动拖至 ${esc(links.shortHms)}）">
                  打开 B 站 (${esc(links.shortHms)}) ↗
                </a>
              </div>
            </div>
            <div class="ctx-drawer hidden" id="ctx-${it.id}"></div>
          </article>
        `;
      }).join("");

      $("hitList").querySelectorAll(".session-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          viewEntireSession(btn.dataset.bvid || "", {
            title: btn.dataset.title || "",
            up_name: btn.dataset.up || "",
            pub_date: btn.dataset.date || ""
          });
        });
      });

      $("hitList").querySelectorAll(".back-overview-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          openSubtitleInOverview(Number(btn.dataset.subId));
        });
      });

      $("hitList").querySelectorAll(".ctx-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          toggleContext(
            parseInt(btn.dataset.id, 10),
            btn.dataset.bvid,
            parseInt(btn.dataset.page, 10),
            parseFloat(btn.dataset.start)
          );
        });
      });

      $("hitList").querySelectorAll(".copy-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          copyTextSafe(btn.dataset.copy || "").then(() => {
            const origHtml = btn.innerHTML;
            btn.textContent = "已复制";
            setTimeout(() => { btn.innerHTML = origHtml; }, 1200);
          }).catch(() => {
            const origHtml = btn.innerHTML;
            btn.textContent = "复制失败";
            setTimeout(() => { btn.innerHTML = origHtml; }, 1200);
          });
        });
      });

      $("hitList").querySelectorAll(".share-card-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          const id = Number(btn.dataset.shareId);
          const item = state.currentItems.find((x) => Number(x.id) === id);
          if (!item || !window.ZhijiangShareCard) return;
          const shareModal = $("shareCardModal");
          const totalSubs = state.stats && state.stats.total_subtitles
            ? `${Math.floor(state.stats.total_subtitles / 10000)}万+`
            : "574万+";
          window.ZhijiangShareCard.open(item, {
            query: ($("qInput") && $("qInput").value) || "",
            totalSubtitlesText: totalSubs,
            openModal: () => openModalAnimated(shareModal),
            closeModal: (immediate) => {
              if (!shareModal) return;
              if (immediate) {
                shareModal.classList.add("hidden");
                shareModal.classList.remove("is-closing");
                syncModalBodyLock();
              } else {
                closeModalAnimated(shareModal);
              }
            },
            fetchContext: async (targetItem) => {
              const qs = new URLSearchParams({
                page: String(targetItem.page || 1),
                start_sec: String(Math.max(0, Number(targetItem.start_sec || 0) - 20)),
                end_sec: String(Number(targetItem.start_sec || 0) + 20),
                limit: "25"
              });
              const r = await fetchProtectedApi(`${API_BASE}/api/v1/videos/${encodeURIComponent(targetItem.bvid)}/subtitles?${qs.toString()}`);
              if (!r.ok) throw await buildFriendlyApiError(r, "加载前后文失败，请稍后再试。");
              const resData = await r.json();
              return resData.items || [];
            }
          });
        });
      });

      $("hitList").querySelectorAll(".badge-source").forEach((el) => {
        el.addEventListener("click", (e) => {
          e.stopPropagation();
          const wasOpen = el.classList.contains("tip-open");
          document.querySelectorAll(".badge-source.tip-open").forEach((other) => {
            other.classList.remove("tip-open");
          });
          if (!wasOpen) el.classList.add("tip-open");
        });
      });

      $("hitList").querySelectorAll("[data-feedback-verdict]").forEach((btn) => {
        btn.addEventListener("click", (e) => {
          e.stopPropagation();
          const row = btn.closest("[data-feedback-row]");
          const id = Number(btn.dataset.feedbackId);
          submitSubtitleFeedback(id, true, null, row);
        });
      });

      $("hitList").querySelectorAll("[data-feedback-open]").forEach((btn) => {
        btn.addEventListener("click", (e) => {
          e.stopPropagation();
          const id = btn.dataset.feedbackOpen;
          const row = btn.closest("[data-feedback-row]");
          const pop = row ? row.querySelector(".feedback-popover") : null;
          if (!pop) return;
          const willOpen = pop.classList.contains("hidden");
          document.querySelectorAll(".feedback-popover:not(.hidden)").forEach((other) => {
            other.classList.add("hidden");
            const owner = other.closest(".hit-feedback-row");
            const ownerBtn = owner ? owner.querySelector("[data-feedback-open]") : null;
            if (ownerBtn) ownerBtn.setAttribute("aria-expanded", "false");
            const ownerCard = other.closest(".hit-card");
            if (ownerCard) ownerCard.classList.remove("is-popover-open");
          });
          pop.classList.toggle("hidden", !willOpen);
          btn.setAttribute("aria-expanded", willOpen ? "true" : "false");
          const card = row ? row.closest(".hit-card") : null;
          if (card) card.classList.toggle("is-popover-open", willOpen);
        });
      });

      $("hitList").querySelectorAll("[data-feedback-reason]").forEach((btn) => {
        btn.addEventListener("click", (e) => {
          e.stopPropagation();
          const row = btn.closest("[data-feedback-row]");
          submitSubtitleFeedback(
            Number(btn.dataset.feedbackId),
            false,
            btn.dataset.feedbackReason || "other",
            row
          );
        });
      });

      $("hitList").querySelectorAll(".hit-select-checkbox").forEach((cb) => {
        cb.addEventListener("click", (e) => e.stopPropagation());
        cb.addEventListener("change", () => {
          toggleExportItem(Number(cb.dataset.selectId));
        });
      });

      $("hitList").querySelectorAll(".hit-card[data-sub-id]").forEach((card) => {
        card.addEventListener("click", (e) => {
          if (!state.exportMode || isMobileViewport()) return;
          if (e.target.closest("a, button, input, label, .ctx-drawer, .hit-feedback-row, .badge-source")) return;
          const sel = window.getSelection ? window.getSelection().toString() : "";
          if (sel) return;
          toggleExportItem(Number(card.dataset.subId));
        });
      });
  }

  function clearSessionOutlineState() {
    state.sessionOutline = null;
    state.sessionOutlineBvid = "";
    state.sessionOutlineLoading = false;
    state.sessionOutlineError = "";
    state.sessionActivePart = null;
    state.sessionJumpSec = null;
    const panel = $("sessionOutlinePanel");
    if (panel) {
      panel.classList.add("hidden");
      panel.innerHTML = "";
    }
  }

  function syncSessionOutlinePanel() {
    const panel = $("sessionOutlinePanel");
    const bv = $("bvidFilter") ? $("bvidFilter").value.trim() : "";
    if (!panel || !bv || !window.ZhijiangSessionOverview) {
      if (panel) panel.classList.add("hidden");
      return;
    }
    window.ZhijiangSessionOverview.renderOutlinePanel(panel, {
      outline: state.sessionOutline,
      loading: state.sessionOutlineLoading,
      errorMsg: state.sessionOutlineError,
      viewMode: state.sessionViewMode,
      activePart: state.sessionActivePart,
      activeJumpSec: state.sessionJumpSec,
      onViewModeChange: (mode) => {
        const nextMode = mode === "cards" ? "cards" : "compact";
        if (state.sessionViewMode === nextMode) return;
        state.sessionViewMode = nextMode;
        syncSessionOutlinePanel();
        if (state.currentItems.length) {
          renderHitsContainer();
          syncExportUI();
        }
      },
      onSelectPart: (partNum) => {
        state.sessionActivePart = partNum || null;
        state.sessionJumpSec = null;
        syncSessionOutlinePanel();
        runSearch(1, false);
      },
      onJumpTime: (sec, partNum) => {
        state.sessionJumpSec = sec;
        if (sec != null && partNum) {
          state.sessionActivePart = partNum;
        }
        syncSessionOutlinePanel();
        runSearch(1, false);
      }
    });
  }

  async function ensureSessionOutline(bvid) {
    const cleanBv = String(bvid || "").trim();
    if (!cleanBv || !window.ZhijiangSessionOverview) {
      clearSessionOutlineState();
      return;
    }
    if (
      state.sessionOutlineBvid.toUpperCase() === cleanBv.toUpperCase() &&
      (state.sessionOutline || state.sessionOutlineLoading)
    ) {
      syncSessionOutlinePanel();
      return;
    }
    state.sessionOutlineBvid = cleanBv;
    state.sessionOutline = null;
    state.sessionOutlineError = "";
    state.sessionOutlineLoading = true;
    syncSessionOutlinePanel();
    try {
      const resp = await fetchProtectedApi(
        `${API_BASE}/api/v1/videos/${encodeURIComponent(cleanBv)}/outline`
      );
      if (state.sessionOutlineBvid.toUpperCase() !== cleanBv.toUpperCase()) return;
      if (!resp.ok) {
        state.sessionOutlineLoading = false;
        state.sessionOutlineError = "暂无法加载本场话题大纲（仍可正常浏览字幕）";
        syncSessionOutlinePanel();
        return;
      }
      const data = await resp.json();
      if (state.sessionOutlineBvid.toUpperCase() !== cleanBv.toUpperCase()) return;
      state.sessionOutline = data;
      state.sessionOutlineLoading = false;
      state.sessionOutlineError = "";
      syncSessionOutlinePanel();
      if (isSessionCompactActive() && state.currentItems.length) {
        renderHitsContainer();
        syncExportUI();
      }
    } catch (_) {
      if (state.sessionOutlineBvid.toUpperCase() !== cleanBv.toUpperCase()) return;
      state.sessionOutlineLoading = false;
      state.sessionOutlineError = "时间轴大纲加载失败（仍可正常浏览字幕）";
      syncSessionOutlinePanel();
    }
  }

  function renderSessionModeBar(bv, items, redirectedFrom) {
    const bar = $("sessionModeBar");
    if (!bar) return;
    if (!bv) {
      bar.classList.add("hidden");
      bar.innerHTML = "";
      state.activeSessionMeta = null;
      return;
    }
    const first = items && items.length ? items[0] : null;
    const meta = {
      bvid: (first && first.bvid) || bv,
      title: (first && first.title) || (state.activeSessionMeta && state.activeSessionMeta.title) || "",
      up_name: (first && first.up_name) || (state.activeSessionMeta && state.activeSessionMeta.up_name) || "",
      pub_date: (first && first.pub_date) || (state.activeSessionMeta && state.activeSessionMeta.pub_date) || ""
    };
    state.activeSessionMeta = meta;
    const isUnattr = !meta.up_name || meta.up_name === "A-SOUL" || meta.up_name === "unknown" || meta.up_name === "未知";
    const roomPart = meta.up_name ? `[${isUnattr ? "未区分直播间" : meta.up_name}] ` : "";
    const datePart = meta.pub_date ? `${meta.pub_date} · ` : "";
    const redirNote = redirectedFrom && redirectedFrom.source_bvid
      ? `<span class="session-mode-redir">（原场次 ${esc(redirectedFrom.source_bvid)} 已换源重定向）</span>`
      : "";
    const backBtn = state.prevSearchState
      ? `<button type="button" class="session-mode-btn primary" id="backPrevSearchBtn">← 返回上次检索</button>`
      : "";
    bar.innerHTML = `
      <div class="session-mode-info">
        <span class="session-mode-tag">本场模式</span>
        <span class="session-mode-title">${esc(roomPart)}${esc(meta.title || meta.bvid)}</span>
        <span class="session-mode-meta">${esc(datePart)}${esc(meta.bvid)}${redirNote} · 搜索框可直接检索本场内台词</span>
      </div>
      <div class="session-mode-actions">
        ${backBtn}
        <button type="button" class="session-mode-btn" id="exitSessionBtn">退出本场</button>
      </div>
    `;
    bar.classList.remove("hidden");
    const backEl = $("backPrevSearchBtn");
    if (backEl) backEl.addEventListener("click", restorePrevSearch);
    const exitEl = $("exitSessionBtn");
    if (exitEl) exitEl.addEventListener("click", exitSessionView);
  }

  function viewEntireSession(bvid, meta) {
    const cleanBv = String(bvid || "").trim();
    if (!cleanBv) return;
    const curBv = $("bvidFilter").value.trim();
    const curQ = $("qInput").value.trim();
    if (!curBv || curBv.toUpperCase() !== cleanBv.toUpperCase() || curQ) {
      state.prevSearchState = {
        q: $("qInput").value,
        dateFrom: $("dateFrom").value,
        dateTo: $("dateTo").value,
        bvid: $("bvidFilter").value,
        sort: $("sortFilter").value,
        pageSize: $("pageSizeFilter") ? $("pageSizeFilter").value : "20",
        fuzzy: $("fuzzyToggle").checked,
        selectedUps: Array.from(state.selectedUps),
        selectedSpeakers: Array.from(state.selectedSpeakers),
        selectedScenes: Array.from(state.selectedScenes),
        page: state.currentPage || 1
      };
    }
    state.activeSessionMeta = { bvid: cleanBv, ...(meta || {}) };
    state.sessionViewMode = "compact";
    state.sessionActivePart = null;
    state.sessionJumpSec = null;
    $("qInput").value = "";
    $("dateFrom").value = "";
    $("dateTo").value = "";
    $("bvidFilter").value = cleanBv;
    if ($("pageSizeFilter")) $("pageSizeFilter").value = "100";
    state.selectedUps.clear();
    state.selectedSpeakers.clear();
    state.selectedScenes.clear();
    state.showMoreMembers = false;
    applyThemeAccent();
    renderMemberChips();
    renderSpeakerChips();
    renderSceneChips();
    renderLandingStatsAndCards();
    updateMobileFilterBadge();
    setMobileFiltersOpen(false);
    syncClearBtn();
    runSearch(1, true);
  }

  function restorePrevSearch() {
    const prev = state.prevSearchState;
    state.prevSearchState = null;
    state.activeSessionMeta = null;
    if (!prev) {
      exitSessionView();
      return;
    }
    $("qInput").value = prev.q || "";
    $("dateFrom").value = prev.dateFrom || "";
    $("dateTo").value = prev.dateTo || "";
    $("bvidFilter").value = prev.bvid || "";
    $("sortFilter").value = prev.sort || "date_desc";
    if ($("pageSizeFilter") && prev.pageSize) {
      $("pageSizeFilter").value = prev.pageSize;
    }
    if (!prev.bvid) clearSessionOutlineState();
    $("fuzzyToggle").checked = prev.fuzzy !== false;
    state.selectedUps = new Set(prev.selectedUps || []);
    state.selectedSpeakers = new Set(prev.selectedSpeakers || []);
    state.selectedScenes = new Set(prev.selectedScenes || []);
    if (
      Array.from(state.selectedUps).some((n) => EXTRA_MEMBERS.has(n)) ||
      Array.from(state.selectedSpeakers).some((n) => EXTRA_MEMBERS.has(n))
    ) {
      state.showMoreMembers = true;
    }
    applyThemeAccent();
    renderMemberChips();
    renderSpeakerChips();
    renderSceneChips();
    updateMobileFilterBadge();
    syncClearBtn();
    if (hasActiveQueryCondition()) {
      runSearch(prev.page || 1, true);
    } else {
      showLandingMode();
    }
  }

  function exitSessionView() {
    state.prevSearchState = null;
    state.activeSessionMeta = null;
    clearSessionOutlineState();
    $("bvidFilter").value = "";
    if ($("pageSizeFilter")) $("pageSizeFilter").value = "20";
    updateMobileFilterBadge();
    if (hasActiveQueryCondition()) {
      runSearch(1, false);
    } else {
      showLandingMode();
    }
  }

  async function toggleContext(subId, bvid, page, startSec) {
    const box = $(`ctx-${subId}`);
    if (!box) return;
    if (!box.classList.contains("hidden")) {
      box.classList.add("hidden");
      return;
    }
    box.classList.remove("hidden");
    box.textContent = "正在加载前后 25 秒上下文…";
    try {
      const qs = new URLSearchParams({
        page: String(page),
        start_sec: String(Math.max(0, startSec - 25)),
        end_sec: String(startSec + 25),
        limit: "30"
      });
      const r = await fetchProtectedApi(`${API_BASE}/api/v1/videos/${encodeURIComponent(bvid)}/subtitles?${qs.toString()}`);
      if (!r.ok) {
        const apiErr = await buildFriendlyApiError(r, "加载前后上下文失败，请稍后重试。");
        box.textContent = apiErr.message;
        return;
      }
      const data = await r.json();
      if (!data.items || !data.items.length) {
        box.textContent = "暂无上下文记录。";
        return;
      }
      box.innerHTML = data.items.map((x) => {
        const spHtml = x.speaker_name
          ? `<span class="ctx-speaker">[${esc(x.speaker_name)}]</span>`
          : "";
        return `
        <div class="ctx-row ${x.id === subId ? "is-hit" : ""}">
          <span class="ctx-ts">${Number(x.start_sec).toFixed(1)}s</span>
          ${spHtml}
          <span>${esc(x.content)}</span>
        </div>
      `;
      }).join("");
    } catch (e) {
      box.textContent = "加载上下文失败。";
    }
  }

  function renderAuthorAndGithub() {
    const author = state.site.author_name || "没品人类之一";
    const biliUrl = state.site.author_bilibili_url || "https://space.bilibili.com/396896138";
    const email = CFG.AUTHOR_EMAIL || state.site.author_email || "";
    const ghUrl = CFG.GITHUB_REPO_URL || state.site.github_url || "";

    $("footerAuthorLink").textContent = `@${author}`;
    $("footerAuthorLink").href = biliUrl;
    $("modalAuthorLink").textContent = `B站 @${author}`;
    $("modalAuthorLink").href = biliUrl;

    const modalEmailRow = $("modalEmailRow");
    const modalEmail = $("modalEmailLink");
    const copyEmailBtn = $("copyEmailBtn");
    if (modalEmailRow && modalEmail) {
      if (email) {
        modalEmailRow.classList.remove("hidden");
        modalEmail.href = `mailto:${email}`;
        modalEmail.textContent = email;
        if (copyEmailBtn) {
          copyEmailBtn.dataset.copy = email;
        }
      } else {
        modalEmailRow.classList.add("hidden");
      }
    }

    const footerGh = $("footerGithubLink");
    const modalGh = $("modalGithubLink");
    if (ghUrl) {
      footerGh.href = ghUrl;
      footerGh.classList.remove("hidden");
      modalGh.href = ghUrl;
      modalGh.textContent = ghUrl;
    } else {
      footerGh.classList.add("hidden");
      modalGh.removeAttribute("href");
      modalGh.textContent = "仓库创建后可在 frontend/config.js 填入 GitHub 链接";
    }
  }

  function syncClearBtn() {
    $("clearInputBtn").classList.toggle("hidden", !$("qInput").value);
    updateMobileFilterBadge();
  }

  let lastStatsFetchAt = 0;

  async function refreshStats(force) {
    const now = Date.now();
    if (!force && now - lastStatsFetchAt < 30000) return;
    lastStatsFetchAt = now;
    try {
      const sRes = await fetch(`${API_BASE}/api/v1/stats`, { cache: "no-store" });
      if (sRes.ok) {
        state.stats = await sRes.json();
        renderLandingStatsAndCards();
        updateSearchPlaceholder();
      }
    } catch (err) {
      // 忽略后台静默刷新失败
    }
  }

  function resetAll() {
    $("qInput").value = "";
    $("dateFrom").value = "";
    $("dateTo").value = "";
    $("bvidFilter").value = "";
    $("sortFilter").value = "date_desc";
    if ($("pageSizeFilter")) $("pageSizeFilter").value = "20";
    $("fuzzyToggle").checked = true;
    state.prevSearchState = null;
    state.activeSessionMeta = null;
    clearSessionOutlineState();
    state.sidebarCollapsed = false;
    state.exportMode = false;
    state.exportSelected.clear();
    state.currentItems = [];
    state.selectedUps.clear();
    state.selectedSpeakers.clear();
    state.selectedScenes.clear();
    state.showMoreMembers = false;
    applyThemeAccent();
    renderMemberChips();
    renderSpeakerChips();
    renderSceneChips();
    renderLandingStatsAndCards();
    updateMobileFilterBadge();
    setMobileFiltersOpen(false);
    syncClearBtn();
    showLandingMode();
    refreshStats(true);
  }

  async function init() {
    applyThemeMode(getSavedThemeMode(), false);
    if ($("dateFrom")) $("dateFrom").value = "";
    if ($("dateTo")) $("dateTo").value = "";
    if ($("bvidFilter")) $("bvidFilter").value = "";
    if ($("sortFilter")) $("sortFilter").value = "date_desc";
    if ($("pageSizeFilter")) $("pageSizeFilter").value = "20";
    if ($("fuzzyToggle")) $("fuzzyToggle").checked = true;
    syncClearBtn();
    renderSceneChips();
    renderAuthorAndGithub();

    const themeBtn = $("themeToggleBtn");
    if (themeBtn) {
      themeBtn.addEventListener("click", cycleThemeMode);
    }
    if (darkMediaQuery && darkMediaQuery.addEventListener) {
      darkMediaQuery.addEventListener("change", () => {
        if (getSavedThemeMode() === "auto") {
          applyThemeMode("auto", false);
        }
      });
    }

    const gridMoreToggle = $("memberGridMoreToggle");
    if (gridMoreToggle) {
      gridMoreToggle.checked = state.showMoreMembers;
      gridMoreToggle.addEventListener("change", (e) => setShowMoreMembers(e.target.checked));
    }

    $("sceneStrip").querySelectorAll(".scene-chip").forEach((btn) => {
      btn.addEventListener("click", () => toggleScene(btn.dataset.scene || ""));
    });

    $("searchForm").addEventListener("submit", (e) => {
      e.preventDefault();
      if (!hasActiveQueryCondition()) {
        $("qInput").focus();
        return;
      }
      if (isMobileViewport()) {
        setMobileFiltersOpen(false);
        $("qInput").blur();
      }
      runSearch(1, isMobileViewport());
    });

    $("qInput").addEventListener("input", syncClearBtn);
    $("clearInputBtn").addEventListener("click", () => {
      $("qInput").value = "";
      syncClearBtn();
      $("qInput").focus();
      if (!hasActiveQueryCondition()) showLandingMode();
    });

    $("resetBtn").addEventListener("click", resetAll);
    if ($("desktopClearFiltersBtn")) {
      $("desktopClearFiltersBtn").addEventListener("click", clearDesktopFiltersOnly);
    }
    if ($("desktopSidebarCollapseBtn")) {
      $("desktopSidebarCollapseBtn").addEventListener("click", () => setDesktopSidebarCollapsed(true));
    }
    if ($("desktopSidebarExpandBtn")) {
      $("desktopSidebarExpandBtn").addEventListener("click", () => setDesktopSidebarCollapsed(false));
    }
    if ($("exportStartBtn")) {
      $("exportStartBtn").addEventListener("click", () => setExportMode(true));
    }
    if ($("exportExitBtn")) {
      $("exportExitBtn").addEventListener("click", () => setExportMode(false));
    }
    if ($("exportSelectPageBtn")) {
      $("exportSelectPageBtn").addEventListener("click", toggleSelectCurrentPage);
    }
    if ($("exportClearSelBtn")) {
      $("exportClearSelBtn").addEventListener("click", clearExportSelection);
    }
    if ($("exportDownloadBtn")) {
      $("exportDownloadBtn").addEventListener("click", exportSelectedToCsv);
    }
    if ($("exportDownloadXmlBtn")) {
      $("exportDownloadXmlBtn").addEventListener("click", exportSelectedToXml);
    }
    if ($("desktopCollapsedExportBtn")) {
      $("desktopCollapsedExportBtn").addEventListener("click", exportSelectedToCsv);
    }
    if ($("desktopCollapsedExportXmlBtn")) {
      $("desktopCollapsedExportXmlBtn").addEventListener("click", exportSelectedToXml);
    }
    const mobileExportTipEl = $("mobileExportTip");
    const dismissMobileExportTipBtn = $("dismissMobileExportTipBtn");
    if (mobileExportTipEl) {
      try {
        if (sessionStorage.getItem("zj_hide_mobile_export_tip") === "1") {
          mobileExportTipEl.classList.add("hidden");
        }
      } catch (_) {}
      if (dismissMobileExportTipBtn) {
        dismissMobileExportTipBtn.addEventListener("click", () => {
          try { sessionStorage.setItem("zj_hide_mobile_export_tip", "1"); } catch (_) {}
          mobileExportTipEl.classList.add("is-dismissing");
          setTimeout(() => {
            mobileExportTipEl.classList.add("hidden");
            mobileExportTipEl.classList.remove("is-dismissing");
          }, 160);
        });
      }
    }
    if ($("mobileResetBtn")) {
      $("mobileResetBtn").addEventListener("click", resetAll);
    }
    if ($("mobileQuickResetBtn")) {
      $("mobileQuickResetBtn").addEventListener("click", resetAll);
    }
    const desktopTipEl = $("desktopTipBanner");
    const dismissDesktopTipBtn = $("dismissDesktopTipBtn");
    if (desktopTipEl) {
      try {
        if (sessionStorage.getItem("zj_hide_desktop_tip") === "1") {
          desktopTipEl.classList.add("hidden");
        }
      } catch (_) {}
      if (dismissDesktopTipBtn) {
        dismissDesktopTipBtn.addEventListener("click", () => {
          try { sessionStorage.setItem("zj_hide_desktop_tip", "1"); } catch (_) {}
          desktopTipEl.classList.add("is-dismissing");
          setTimeout(() => {
            desktopTipEl.classList.add("hidden");
            desktopTipEl.classList.remove("is-dismissing");
          }, 160);
        });
      }
    }
    const sheetMoreToggle = $("sheetMoreMembersToggle");
    if (sheetMoreToggle) {
      sheetMoreToggle.checked = state.showMoreMembers;
      sheetMoreToggle.addEventListener("change", (e) => setShowMoreMembers(e.target.checked));
    }
    if ($("mobileFilterToggle")) {
      $("mobileFilterToggle").addEventListener("click", () => {
        const sheet = $("mobileFilterSheet");
        setMobileFiltersOpen(!(sheet && sheet.classList.contains("is-open")));
      });
    }
    if ($("closeFilterSheetBtn")) {
      $("closeFilterSheetBtn").addEventListener("click", () => setMobileFiltersOpen(false));
    }
    if ($("applyFilterSheetBtn")) {
      $("applyFilterSheetBtn").addEventListener("click", () => {
        setMobileFiltersOpen(false);
        if (hasActiveQueryCondition()) runSearch(1, true);
      });
    }
    if ($("mobileFilterSheet")) {
      $("mobileFilterSheet").addEventListener("click", (e) => {
        if (e.target === $("mobileFilterSheet")) setMobileFiltersOpen(false);
      });
      attachSheetSwipeDismiss($("mobileFilterSheet"), ".filter-sheet-card", ".filter-sheet-body", (immediate) => {
        setMobileFiltersOpen(false, immediate);
      });
    }
    const annCard = $("announcementCard");
    if (annCard) {
      annCard.addEventListener("click", (e) => {
        if (!isMobileViewport() || state.announcementsExpanded) return;
        if (e.target.closest("button, a")) return;
        state.announcementsExpanded = true;
        if (state.stats) renderAnnouncements(state.stats.announcements);
      });
    }
    const mobileMq = window.matchMedia ? window.matchMedia("(max-width: 640px)") : null;
    if (mobileMq && mobileMq.addEventListener) {
      mobileMq.addEventListener("change", () => {
        if (!isMobileViewport()) setMobileFiltersOpen(false);
        document.body.classList.toggle("is-export-mode", state.exportMode && state.hasSearched && !isMobileViewport());
        syncExportUI();
        updateSearchPlaceholder();
        if (state.stats) renderAnnouncements(state.stats.announcements);
      });
    }
    const desktopSidebarMq = window.matchMedia ? window.matchMedia("(min-width: 960px)") : null;
    if (desktopSidebarMq && desktopSidebarMq.addEventListener) {
      desktopSidebarMq.addEventListener("change", () => {
        updateSearchPlaceholder();
      });
    }
    const backTopBtn = $("backToTopBtn");
    if (backTopBtn) {
      const syncBackTop = () => {
        const show = window.scrollY >= 360;
        backTopBtn.classList.toggle("is-visible", show);
        backTopBtn.setAttribute("aria-hidden", show ? "false" : "true");
        backTopBtn.tabIndex = show ? 0 : -1;
      };
      window.addEventListener("scroll", syncBackTop, { passive: true });
      backTopBtn.addEventListener("click", () => {
        window.scrollTo({ top: 0, behavior: "smooth" });
      });
      syncBackTop();
    }
    $("brandHome").addEventListener("click", resetAll);
    const annToggle = $("announcementToggle");
    if (annToggle) {
      annToggle.addEventListener("click", () => {
        state.announcementsExpanded = !state.announcementsExpanded;
        if (state.stats) renderAnnouncements(state.stats.announcements);
      });
    }

    ["dateFrom", "dateTo", "sortFilter", "pageSizeFilter", "fuzzyToggle"].forEach((id) => {
      const el = $(id);
      if (el) {
        el.addEventListener("change", () => {
          updateMobileFilterBadge();
          if (hasActiveQueryCondition()) runSearch(1, false);
        });
      }
    });

    $("bvidFilter").addEventListener("input", updateMobileFilterBadge);
    $("bvidFilter").addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        if (isMobileViewport()) setMobileFiltersOpen(false);
        runSearch(1, isMobileViewport());
      }
    });

    // 关于 / 作者弹窗、精简 Q&A 弹窗与更新日志弹窗
    const aboutModal = $("aboutModal");
    const openModal = () => openModalAnimated(aboutModal);
    const closeModal = (immediate) => {
      if (immediate && aboutModal) {
        aboutModal.classList.add("hidden");
        aboutModal.classList.remove("is-closing");
        syncModalBodyLock();
      } else {
        closeModalAnimated(aboutModal);
      }
    };
    $("aboutBtn").addEventListener("click", openModal);
    $("footerAboutBtn").addEventListener("click", (e) => { e.preventDefault(); openModal(); });
    $("closeModalBtn").addEventListener("click", () => closeModal(false));
    aboutModal.addEventListener("click", (e) => {
      if (e.target === aboutModal) closeModal(false);
    });
    attachSheetSwipeDismiss(aboutModal, ".modal-card", null, closeModal);
    const copyEmailBtn = $("copyEmailBtn");
    if (copyEmailBtn) {
      copyEmailBtn.addEventListener("click", () => {
        const emailText = copyEmailBtn.dataset.copy || CFG.AUTHOR_EMAIL || state.site.author_email || "";
        if (!emailText) return;
        copyTextSafe(emailText).then(() => {
          copyEmailBtn.textContent = "已复制";
          setTimeout(() => { copyEmailBtn.textContent = "复制"; }, 1200);
        }).catch(() => {
          copyEmailBtn.textContent = "复制失败";
          setTimeout(() => { copyEmailBtn.textContent = "复制"; }, 1200);
        });
      });
    }

    const qaModal = $("qaModal");
    let qaMobileTrimmed = false;
    const openQaModal = () => {
      if (qaModal) {
        if (isMobileViewport() && !qaMobileTrimmed) {
          qaModal.querySelectorAll(".qa-item").forEach((item, idx) => {
            if (idx >= 2) item.removeAttribute("open");
          });
          qaMobileTrimmed = true;
        }
        openModalAnimated(qaModal);
      }
    };
    const closeQaModal = (immediate) => {
      if (immediate && qaModal) {
        qaModal.classList.add("hidden");
        qaModal.classList.remove("is-closing");
        syncModalBodyLock();
      } else {
        closeModalAnimated(qaModal);
      }
    };
    if ($("qaBtn")) $("qaBtn").addEventListener("click", openQaModal);
    if ($("closeQaModalBtn")) $("closeQaModalBtn").addEventListener("click", () => closeQaModal(false));
    if (qaModal) {
      qaModal.addEventListener("click", (e) => {
        if (e.target === qaModal) closeQaModal(false);
      });
      attachSheetSwipeDismiss(qaModal, ".modal-card", ".qa-list", closeQaModal);
    }
    if ($("qaToAboutBtn")) {
      $("qaToAboutBtn").addEventListener("click", () => {
        closeQaModal(true);
        openModal();
      });
    }

    const changelogModal = $("changelogModal");
    const openChangelogModal = () => openModalAnimated(changelogModal);
    const closeChangelogModal = (immediate) => {
      if (immediate && changelogModal) {
        changelogModal.classList.add("hidden");
        changelogModal.classList.remove("is-closing");
        syncModalBodyLock();
      } else {
        closeModalAnimated(changelogModal);
      }
    };
    if ($("changelogBtn")) $("changelogBtn").addEventListener("click", openChangelogModal);
    if ($("announcementChangelogBtn")) $("announcementChangelogBtn").addEventListener("click", openChangelogModal);
    if ($("footerChangelogBtn")) {
      $("footerChangelogBtn").addEventListener("click", (e) => {
        e.preventDefault();
        openChangelogModal();
      });
    }
    if ($("closeChangelogModalBtn")) $("closeChangelogModalBtn").addEventListener("click", () => closeChangelogModal(false));
    if (changelogModal) {
      changelogModal.addEventListener("click", (e) => {
        if (e.target === changelogModal) closeChangelogModal(false);
      });
      attachSheetSwipeDismiss(changelogModal, ".modal-card", ".changelog-timeline", closeChangelogModal);
    }

    const shareCardModal = $("shareCardModal");
    const closeShareCardModal = (immediate) => {
      if (!shareCardModal) return;
      if (immediate) {
        shareCardModal.classList.add("hidden");
        shareCardModal.classList.remove("is-closing");
        syncModalBodyLock();
      } else {
        closeModalAnimated(shareCardModal);
      }
    };
    if (shareCardModal) {
      shareCardModal.addEventListener("click", (e) => {
        if (e.target === shareCardModal) closeShareCardModal(false);
      });
      attachSheetSwipeDismiss(shareCardModal, ".modal-card", ".share-card-stage", closeShareCardModal);
    }

    document.addEventListener("keydown", (e) => {
      if (e.key !== "Escape") return;
      if ($("mobileFilterSheet") && $("mobileFilterSheet").classList.contains("is-open")) setMobileFiltersOpen(false);
      if (shareCardModal && !shareCardModal.classList.contains("hidden")) closeShareCardModal();
      if (changelogModal && !changelogModal.classList.contains("hidden")) closeChangelogModal();
      if (qaModal && !qaModal.classList.contains("hidden")) closeQaModal();
      if ($("aboutModal") && !$("aboutModal").classList.contains("hidden")) closeModal();
    });

    try {
      const [mRes, sRes, cRes] = await Promise.all([
        fetch(`${API_BASE}/api/v1/members`, { cache: "no-store" }),
        fetch(`${API_BASE}/api/v1/stats?track=1`, { cache: "no-store" }),
        fetch(`${API_BASE}/api/v1/config`, { cache: "no-store" })
      ]);
      if (mRes.ok) {
        captureSessionHeader(mRes);
        const mData = await mRes.json();
        state.members = mData.members || [];
        if (mData.site) {
          state.site = { ...state.site, ...mData.site };
        }
      }
      if (sRes.ok) {
        captureSessionHeader(sRes);
        state.stats = await sRes.json();
        lastStatsFetchAt = Date.now();
      }
      if (cRes.ok) {
        captureSessionHeader(cRes);
        applyFeedbackConfig(await cRes.json());
      }
    } catch (err) {
      // 后端不可达时保留默认成员卡片
    }

    const reportsBtn = $("annualReportLink");
    const reportsMenu = $("reportsDropdownMenu");
    function closeReportsMenu() {
      if (!reportsMenu || reportsMenu.classList.contains("hidden")) return;
      reportsMenu.classList.add("hidden");
      if (reportsBtn) reportsBtn.setAttribute("aria-expanded", "false");
    }
    function positionReportsMenu() {
      if (!reportsBtn || !reportsMenu) return;
      const rect = reportsBtn.getBoundingClientRect();
      const menuW = Math.min(312, window.innerWidth - 24);
      let left = rect.left;
      if (left + menuW > window.innerWidth - 12) {
        left = Math.max(12, window.innerWidth - 12 - menuW);
      }
      reportsMenu.style.left = `${Math.max(12, left)}px`;
      reportsMenu.style.top = `${Math.round(rect.bottom + 8)}px`;
    }
    if (reportsBtn && reportsMenu) {
      reportsBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        const willOpen = reportsMenu.classList.contains("hidden");
        if (willOpen) {
          reportsMenu.classList.remove("hidden");
          reportsBtn.setAttribute("aria-expanded", "true");
          positionReportsMenu();
        } else {
          closeReportsMenu();
        }
      });
      reportsMenu.addEventListener("click", (e) => e.stopPropagation());
      window.addEventListener("resize", closeReportsMenu);
      window.addEventListener("scroll", closeReportsMenu, { passive: true });
      document.addEventListener("keydown", (e) => {
        if (e.key === "Escape") closeReportsMenu();
      });
    }

    document.addEventListener("click", () => {
      closeReportsMenu();
      document.querySelectorAll(".badge-source.tip-open").forEach((el) => {
        el.classList.remove("tip-open");
      });
      document.querySelectorAll(".feedback-popover:not(.hidden)").forEach((pop) => {
        pop.classList.add("hidden");
        const owner = pop.closest(".hit-feedback-row");
        const ownerBtn = owner ? owner.querySelector("[data-feedback-open]") : null;
        if (ownerBtn) ownerBtn.setAttribute("aria-expanded", "false");
        const ownerCard = pop.closest(".hit-card");
        if (ownerCard) ownerCard.classList.remove("is-popover-open");
      });
    });

    document.addEventListener("visibilitychange", () => {
      if (document.visibilityState === "visible" && !state.hasSearched) {
        refreshStats(false);
      }
    });

    renderMemberChips();
    renderSpeakerChips();
    renderLandingStatsAndCards();
    renderAuthorAndGithub();
    updateSearchPlaceholder();
    updateMobileFilterBadge();

    // 枝江记账本双向互通入口 + URL ?bvid= 参数直达本场字幕
    const ledgerLink = $("ledgerSiteLink");
    if (ledgerLink) {
      const explicitLedger = String(CFG.LEDGER_SITE_URL || "").trim();
      if (explicitLedger) {
        ledgerLink.href = explicitLedger;
      } else if ((location.hostname === "127.0.0.1" || location.hostname === "localhost") && location.port === "8000") {
        ledgerLink.href = `${location.protocol}//${location.hostname}:8010/`;
      } else {
        ledgerLink.href = "/ledger/";
      }
    }
    try {
      const sp = new URLSearchParams(window.location.search);
      const initBvid = (sp.get("bvid") || "").trim();
      const initQ = (sp.get("q") || "").trim();
      if (initQ && $("qInput")) $("qInput").value = initQ;
      if (initBvid && $("bvidFilter")) {
        $("bvidFilter").value = initBvid;
        state.sessionViewMode = initQ ? "cards" : "compact";
        if (!initQ && $("pageSizeFilter")) $("pageSizeFilter").value = "100";
        updateMobileFilterBadge();
        runSearch(1, false);
      } else if (initQ) {
        runSearch(1, false);
      }
    } catch (e) {}
  }

  document.addEventListener("DOMContentLoaded", init);
})();
