(function (global) {
  "use strict";

  function esc(str) {
    return String(str || "").replace(/[&<>"]/g, (ch) => (
      { "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;" }[ch]
    ));
  }

  function formatDurationShort(totalSec) {
    const s = Math.max(0, Math.round(Number(totalSec) || 0));
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    if (h > 0) return `${h}小时${m > 0 ? m + "分" : ""}`;
    if (m > 0) return `${m}分钟`;
    return `${s}秒`;
  }

  function formatShortHms(sec) {
    const total = Math.max(0, Math.floor(Number(sec) || 0));
    const h = Math.floor(total / 3600);
    const m = Math.floor((total % 3600) / 60);
    const s = total % 60;
    const pad = (n) => String(n).padStart(2, "0");
    return h > 0 ? `${pad(h)}:${pad(m)}:${pad(s)}` : `${pad(m)}:${pad(s)}`;
  }

  function resolveSpeaker(item) {
    const sp = String(item.speaker_name || "").trim();
    if (sp) return sp;
    if (item.scene_type === "solo" && item.up_name) return String(item.up_name);
    return "";
  }

  function isTouchMobileViewport() {
    return window.innerWidth <= 720;
  }

  function renderOutlinePanel(containerEl, opts) {
    if (!containerEl) return;
    const {
      outline,
      loading,
      errorMsg,
      viewMode,
      activePart,
      activeJumpSec,
      onViewModeChange,
      onSelectPart,
      onJumpTime
    } = opts;

    containerEl.classList.remove("hidden");

    const parts = (outline && Array.isArray(outline.parts)) ? outline.parts : [];
    const multiPart = parts.length > 1;
    const effectivePart = activePart || (parts.length ? parts[0].page : 1);
    const currentPartObj = parts.find((p) => Number(p.page) === Number(effectivePart)) || parts[0] || null;
    const segments = (currentPartObj && Array.isArray(currentPartObj.segments)) ? currentPartObj.segments : [];

    let metaText = loading ? "正在加载本场时间轴…" : "";
    if (outline) {
      const durStr = outline.total_duration_sec ? ` · 约 ${formatDurationShort(outline.total_duration_sec)}` : "";
      const srcStr = outline.source_label ? ` · ${outline.source_label}` : "";
      metaText = `共 ${Number(outline.total_lines || 0).toLocaleString("zh-CN")} 句${durStr}${srcStr}`;
    } else if (errorMsg) {
      metaText = errorMsg;
    }

    const partsHtml = multiPart
      ? `<div class="session-parts-bar" role="tablist" aria-label="切换分P">
          <span class="session-strip-label">分P</span>
          <button type="button" class="session-part-chip${!activePart ? " active" : ""}" data-part="">全部 (${parts.length})</button>
          ${parts.map((p) => {
            const label = p.part_title && p.part_title !== outline.title
              ? `P${p.page} ${p.part_title}`
              : `P${p.page}`;
            const isAct = Number(activePart) === Number(p.page);
            return `<button type="button" class="session-part-chip${isAct ? " active" : ""}" data-part="${p.page}">
              ${esc(label)} <span class="session-part-cnt">${Number(p.line_count || 0).toLocaleString("zh-CN")}句</span>
            </button>`;
          }).join("")}
        </div>`
      : "";

    let timebarHtml = "";
    if (segments.length > 1) {
      const isFromStart = activeJumpSec == null;
      const pills = segments.map((seg) => {
        const isAct = activeJumpSec != null && Number(activeJumpSec) === Number(seg.start_sec);
        const label = seg.start_sec === 0 ? "00:00" : seg.start_hms;
        return `<button type="button" class="session-time-pill${isAct ? " active" : ""}"
          data-jump-sec="${seg.start_sec}" data-jump-part="${currentPartObj.page}"
          title="跳至 ${esc(seg.start_hms)} 起按页浏览">${esc(label)}</button>`;
      }).join("");
      timebarHtml = `
        <div class="session-timebar" role="navigation" aria-label="按时间点跳转">
          <span class="session-strip-label">跳转${multiPart && !activePart ? ` (P${currentPartObj.page})` : ""}</span>
          <button type="button" class="session-time-pill${isFromStart ? " active" : ""}" data-jump-sec="">从头开始</button>
          ${pills}
        </div>`;
    }

    const navStripHtml = (partsHtml || timebarHtml)
      ? `<div class="session-nav-strip">${partsHtml}${timebarHtml}</div>`
      : "";

    containerEl.innerHTML = `
      <div class="session-outline-head">
        <div class="session-outline-title-wrap">
          <span class="session-outline-heading">
            <span class="session-outline-dot" aria-hidden="true"></span>
            <span>整场字幕一览</span>
          </span>
          <span class="session-outline-meta">${esc(metaText)}</span>
        </div>
        <div class="session-outline-controls">
          <div class="session-view-switch" role="group" aria-label="切换阅读视图">
            <button type="button" class="session-view-opt${viewMode === "compact" ? " active" : ""}" data-view-mode="compact">字幕一览</button>
            <button type="button" class="session-view-opt${viewMode === "cards" ? " active" : ""}" data-view-mode="cards">卡片视图</button>
          </div>
        </div>
      </div>
      ${navStripHtml}
    `;

    containerEl.querySelectorAll("[data-view-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (onViewModeChange) onViewModeChange(btn.dataset.viewMode);
      });
    });
    containerEl.querySelectorAll("[data-part].session-part-chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        const val = btn.dataset.part ? parseInt(btn.dataset.part, 10) : null;
        if (onSelectPart) onSelectPart(val);
      });
    });
    containerEl.querySelectorAll("[data-jump-sec]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const raw = btn.dataset.jumpSec;
        if (raw === "") {
          if (onJumpTime) onJumpTime(null, activePart);
          return;
        }
        const sec = parseFloat(raw);
        const pNum = parseInt(btn.dataset.jumpPart, 10) || null;
        if (onJumpTime) onJumpTime(sec, pNum);
      });
    });
  }

  function renderCompactTranscript(containerEl, items, opts) {
    if (!containerEl) return;
    const {
      q,
      fuzzyExpanded,
      exportMode,
      exportSelected,
      multiPart,
      activePart,
      getTheme,
      highlightText,
      buildJumpLinks,
      copyTextSafe,
      onToggleExportItem,
      onOpenInCardView
    } = opts;

    const showPageTag = Boolean(multiPart && !activePart);
    const mobileTouch = isTouchMobileViewport();

    function speakerPillHtml(sp) {
      if (!sp) return "";
      if (sp === "其他/原声") {
        return `<span class="tr-speaker tr-speaker-other">原声/其他</span>`;
      }
      const firstSp = sp.split("+")[0];
      const st = getTheme(firstSp);
      return `<span class="tr-speaker" style="--sp-color:${st.color};--sp-bg:${st.bg};--sp-ink:${st.ink};">${esc(sp)}</span>`;
    }

    const firstHms = items.length ? formatShortHms(items[0].start_sec) : "00:00";
    const lastHms = items.length ? formatShortHms(items[items.length - 1].start_sec) : "00:00";
    const rangeText = `本页时段 ${firstHms} – ${lastHms}（${items.length} 句）`;
    const modeHint = exportMode
      ? "批量导出选择中 · 勾选条目即可本地导出"
      : (mobileTouch ? "点击时间直唤 B 站对应秒数" : "点击时间直达 B 站原片对应秒数");

    const rowsHtml = items.map((it) => {
      const links = buildJumpLinks(it);
      const jumpHref = mobileTouch ? links.appUrl : links.href;
      const jumpTarget = mobileTouch ? "" : ` target="_blank" rel="noopener noreferrer"`;
      const hms = formatShortHms(it.start_sec);
      const timeLabel = showPageTag ? `P${it.page} ${hms}` : hms;
      const sp = resolveSpeaker(it);
      const spHtml = speakerPillHtml(sp);
      const isChecked = exportSelected && exportSelected.has(Number(it.id));
      const cbHtml = exportMode
        ? `<input type="checkbox" class="tr-select-cb" data-select-id="${Number(it.id)}" ${isChecked ? "checked" : ""} aria-label="勾选导出" />`
        : "";
      return `
        <div class="tr-row${isChecked ? " is-selected" : ""}" data-sub-id="${Number(it.id)}" data-up="${esc(it.up_name)}">
          <div class="tr-left">
            ${cbHtml}
            <a class="tr-time" href="${esc(jumpHref)}"${jumpTarget}
              title="空降 B 站 ${esc(timeLabel)}">${esc(timeLabel)} ↗</a>
          </div>
          <div class="tr-body">${spHtml}${highlightText(it.content, q, fuzzyExpanded)}</div>
          <div class="tr-actions">
            <button type="button" class="tr-act-btn tr-open-card" data-card-id="${Number(it.id)}" title="切到卡片视图定位到此句（可看前后上下文 / 生成分享图 / 一键纠错反馈）"><span class="label-desktop">详情/反馈</span><span class="label-mobile">详情</span></button>
            <button type="button" class="tr-act-btn tr-copy-text" data-copy-text="${esc(it.content)}" title="复制本句台词">复制</button>
            <button type="button" class="tr-act-btn tr-copy-link" data-copy-link="${esc(links.copyUrl)}" title="复制 B 站空降链接">链接</button>
          </div>
        </div>`;
    }).join("");

    containerEl.innerHTML = `
      <div class="transcript-sheet">
        <div class="transcript-sheet-bar">
          <span class="transcript-progress-pill">${esc(rangeText)}</span>
          <span>${esc(modeHint)}</span>
        </div>
        <div class="transcript-rows">${rowsHtml}</div>
      </div>
    `;

    containerEl.querySelectorAll(".tr-open-card").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (onOpenInCardView) {
          onOpenInCardView(Number(btn.dataset.cardId));
        }
      });
    });

    containerEl.querySelectorAll(".tr-copy-text").forEach((btn) => {
      btn.addEventListener("click", () => {
        copyTextSafe(btn.dataset.copyText || "").then(() => {
          const orig = btn.textContent;
          btn.textContent = "已复制";
          setTimeout(() => { btn.textContent = orig; }, 1100);
        }).catch(() => {});
      });
    });

    containerEl.querySelectorAll(".tr-copy-link").forEach((btn) => {
      btn.addEventListener("click", () => {
        copyTextSafe(btn.dataset.copyLink || "").then(() => {
          const orig = btn.textContent;
          btn.textContent = "已复制";
          setTimeout(() => { btn.textContent = orig; }, 1100);
        }).catch(() => {});
      });
    });

    containerEl.querySelectorAll(".tr-select-cb").forEach((cb) => {
      cb.addEventListener("change", () => {
        if (onToggleExportItem) {
          onToggleExportItem(Number(cb.dataset.selectId), cb.checked, cb);
        }
      });
    });
  }

  global.ZhijiangSessionOverview = {
    formatDurationShort,
    formatShortHms,
    renderOutlinePanel,
    renderCompactTranscript
  };
})(window);
