(function () {
  "use strict";

  const STORAGE_KEY = "zj_corpus_tour_v1_done";
  const MOBILE_QUERY = "(max-width: 640px)";

  function isMobile() {
    return Boolean(window.matchMedia && window.matchMedia(MOBILE_QUERY).matches);
  }

  function hasSeenTour() {
    try {
      return localStorage.getItem(STORAGE_KEY) === "1";
    } catch (_) {
      return false;
    }
  }

  function markTourSeen() {
    try {
      localStorage.setItem(STORAGE_KEY, "1");
    } catch (_) {}
  }

  function isElementVisible(el) {
    if (!el || !el.isConnected) return false;
    const style = window.getComputedStyle(el);
    if (style.display === "none" || style.visibility === "hidden") {
      return false;
    }
    if (Number(style.opacity) === 0 && (!style.animationName || style.animationName === "none")) {
      return false;
    }
    const r = el.getBoundingClientRect();
    return r.width > 1 && r.height > 1;
  }

  function resolveTargetElements(target) {
    if (!target) return [];
    const list = typeof target === "function" ? target() : target;
    const items = Array.isArray(list) ? list : [list];
    const resolved = [];
    for (const item of items) {
      if (!item) continue;
      const el = typeof item === "string" ? document.querySelector(item) : item;
      if (isElementVisible(el)) resolved.push(el);
    }
    return resolved;
  }

  function getUnionRect(elements) {
    if (!elements.length) return null;
    let left = Infinity;
    let top = Infinity;
    let right = -Infinity;
    let bottom = -Infinity;
    for (const el of elements) {
      const r = el.getBoundingClientRect();
      if (r.left < left) left = r.left;
      if (r.top < top) top = r.top;
      if (r.right > right) right = r.right;
      if (r.bottom > bottom) bottom = r.bottom;
    }
    if (!Number.isFinite(left) || right <= left || bottom <= top) return null;
    return {
      left,
      top,
      right,
      bottom,
      width: right - left,
      height: bottom - top,
    };
  }

  function isFixedOrSticky(el) {
    let cur = el;
    while (cur && cur !== document.body && cur !== document.documentElement) {
      const pos = window.getComputedStyle(cur).position;
      if (pos === "fixed" || pos === "sticky") return true;
      cur = cur.parentElement;
    }
    return false;
  }

  function getHeaderHeight() {
    const header = document.querySelector(".site-header");
    if (!header) return 68;
    const rect = header.getBoundingClientRect();
    return Math.max(52, Math.ceil(rect.bottom));
  }

  function closeOpenOverlays() {
    const filterSheet = document.getElementById("mobileFilterSheet");
    if (filterSheet && filterSheet.classList.contains("is-open")) {
      document.getElementById("closeFilterSheetBtn")?.click();
    }
    const modalPairs = [
      ["shareCardModal", "closeShareCardBtn"],
      ["qaModal", "closeQaModalBtn"],
      ["changelogModal", "closeChangelogModalBtn"],
      ["aboutModal", "closeModalBtn"],
    ];
    for (const [modalId, closeId] of modalPairs) {
      const m = document.getElementById(modalId);
      if (m && !m.classList.contains("hidden")) {
        document.getElementById(closeId)?.click();
      }
    }
  }

  function hasAnyBlockingModalOpen() {
    const ids = ["shareCardModal", "qaModal", "changelogModal", "aboutModal"];
    for (const id of ids) {
      const el = document.getElementById(id);
      if (el && !el.classList.contains("hidden")) return true;
    }
    const sheet = document.getElementById("mobileFilterSheet");
    return Boolean(sheet && sheet.classList.contains("is-open"));
  }

  function isResultsView() {
    return document.body.classList.contains("is-results-view");
  }

  function ensureDesktopSidebarExpanded() {
    if (!isMobile() && document.body.classList.contains("is-desktop-sidebar-collapsed")) {
      document.getElementById("desktopSidebarExpandBtn")?.click();
    }
  }

  let demoStartedFromResults = false;
  let demoSnapshot = null;

  function buildDemoHitCardsHtml(exportActive) {
    const selCls = exportActive ? " is-selected" : "";
    const chkAttr = exportActive ? " checked" : "";
    const selTxt = exportActive ? "已选" : "选择";
    return `
      <article class="hit-card${selCls}" data-tour-demo-card="1" style="--m-color:var(--c-jiaran);--m-bg:var(--c-jiaran-bg);--m-ink:var(--c-jiaran-ink);--i:0;">
        <label class="hit-select-control">
          <input type="checkbox" class="hit-select-checkbox"${chkAttr} disabled aria-label="示例勾选" />
          <span class="hit-select-box" aria-hidden="true">
            <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"></polyline></svg>
          </span>
          <span class="hit-select-text">${selTxt}</span>
        </label>
        <div class="hit-meta">
          <div class="hit-meta-primary">
            <span class="badge badge-member"><span class="color-dot" style="background:var(--c-jiaran);"></span><span class="label-desktop">嘉然直播间</span><span class="label-mobile">嘉然</span></span>
            <span class="badge badge-speaker-ok badge-speaker-redundant">发言: 嘉然 ✓</span>
            <span class="badge badge-time">00:42:18<span class="label-desktop"> ~ 00:42:23</span></span>
            <span class="hit-meta-date">2026-12-18</span>
          </div>
          <div class="hit-meta-secondary">
            <span class="badge badge-scene">单播</span>
            <span class="badge badge-source badge-source-fused"><span class="label-desktop">源：Qwen3 + 官方融合</span><span class="label-mobile">融合字幕</span></span>
            <span class="hit-meta-bvid">BV1DemoExample · P1</span>
          </div>
        </div>
        <div class="hit-content">今天真的超级<mark>开心</mark>呀，谢谢大家一直陪着我们！</div>
        <div class="hit-foot">
          <div class="hit-title">【引导示例】直播回放台词检索结果演示</div>
          <div class="hit-actions">
            <button type="button" class="act-link" tabindex="-1"><span class="label-desktop">前后上下文</span><span class="label-mobile">上下文</span></button>
            <button type="button" class="act-link" tabindex="-1">查本场</button>
            <button type="button" class="act-link" tabindex="-1"><span class="label-desktop">复制链接</span><span class="label-mobile">复制</span></button>
            <button type="button" class="act-link" tabindex="-1"><span class="label-desktop">分享卡片</span><span class="label-mobile">分享图</span></button>
            <span class="act-link act-web-link">B站原片 (42:18) ↗</span>
            <span class="act-link act-app-link">打开 B 站 (42:18) ↗</span>
          </div>
        </div>
      </article>
      <article class="hit-card${selCls}" data-tour-demo-card="2" style="--m-color:var(--c-beila);--m-bg:var(--c-beila-bg);--m-ink:var(--c-beila-ink);--i:1;">
        <label class="hit-select-control">
          <input type="checkbox" class="hit-select-checkbox"${chkAttr} disabled aria-label="示例勾选" />
          <span class="hit-select-box" aria-hidden="true">
            <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"></polyline></svg>
          </span>
          <span class="hit-select-text">${selTxt}</span>
        </label>
        <div class="hit-meta">
          <div class="hit-meta-primary">
            <span class="badge badge-member"><span class="color-dot" style="background:var(--c-beila);"></span><span class="label-desktop">贝拉直播间</span><span class="label-mobile">贝拉</span></span>
            <span class="badge badge-speaker" style="--sp-color:var(--c-nailin);--sp-bg:var(--c-nailin-bg);--sp-ink:var(--c-nailin-ink);"><span class="label-desktop">发言: </span>乃琳</span>
            <span class="badge badge-time">01:15:04<span class="label-desktop"> ~ 01:15:09</span></span>
            <span class="hit-meta-date">2026-12-12</span>
          </div>
          <div class="hit-meta-secondary">
            <span class="badge badge-scene">团播</span>
            <span class="badge badge-source badge-source-fused"><span class="label-desktop">源：Qwen3 + 官方融合</span><span class="label-mobile">融合字幕</span></span>
            <span class="hit-meta-bvid">BV1DemoExample2 · P2</span>
          </div>
        </div>
        <div class="hit-content">那待会儿我们再把这首歌一起<mark>开心</mark>合唱一遍吧！</div>
        <div class="hit-foot">
          <div class="hit-title">【引导示例】团播声纹区分发言人演示</div>
          <div class="hit-actions">
            <button type="button" class="act-link" tabindex="-1"><span class="label-desktop">前后上下文</span><span class="label-mobile">上下文</span></button>
            <button type="button" class="act-link" tabindex="-1">查本场</button>
            <button type="button" class="act-link" tabindex="-1"><span class="label-desktop">复制链接</span><span class="label-mobile">复制</span></button>
            <button type="button" class="act-link" tabindex="-1"><span class="label-desktop">分享卡片</span><span class="label-mobile">分享图</span></button>
            <span class="act-link act-web-link">B站原片 (1:15:04) ↗</span>
            <span class="act-link act-app-link">打开 B 站 (1:15:04) ↗</span>
          </div>
        </div>
      </article>
    `;
  }

  function buildDemoSessionOverviewHtml() {
    return {
      outline: `
        <div class="session-outline-head">
          <div class="session-outline-title-wrap">
            <span class="session-outline-heading">
              <span class="session-outline-dot" aria-hidden="true"></span>
              <span>整场字幕一览</span>
            </span>
            <span class="session-outline-meta">引导示例 · 共 2,294 句 · 约 2小时23分</span>
          </div>
          <div class="session-outline-controls">
            <div class="session-view-switch" role="group">
              <button type="button" class="session-view-opt active" tabindex="-1">字幕一览</button>
              <button type="button" class="session-view-opt" tabindex="-1">卡片视图</button>
            </div>
          </div>
        </div>
        <div class="session-nav-strip">
          <div class="session-timebar">
            <span class="session-strip-label">跳转</span>
            <button type="button" class="session-time-pill active" tabindex="-1">从头开始</button>
            <button type="button" class="session-time-pill" tabindex="-1">00:00</button>
            <button type="button" class="session-time-pill" tabindex="-1">10:00</button>
            <button type="button" class="session-time-pill" tabindex="-1">20:00</button>
            <button type="button" class="session-time-pill" tabindex="-1">30:00</button>
          </div>
        </div>
      `,
      sheet: `
        <div class="transcript-sheet" data-tour-demo-overview="1">
          <div class="transcript-sheet-bar">
            <span class="transcript-progress-pill">本页时段 13:22 – 18:45（100 句）</span>
            <span>点击时间直达 B 站 · 发现错字点「详情/反馈」一键报错</span>
          </div>
          <div class="transcript-rows">
            <div class="tr-row">
              <div class="tr-left"><span class="tr-time">13:22 ↗</span></div>
              <div class="tr-body"><span class="tr-speaker" style="--sp-color:var(--c-nailin);--sp-bg:var(--c-nailin-bg);--sp-ink:var(--c-nailin-ink);">乃琳</span>嗨嗨，大家晚上好，我是 A-SOUL 的乃琳 Eileen 哦，东嘎西嘎哈米嘎，关注乃琳多贼啦！</div>
              <div class="tr-actions">
                <button type="button" class="tr-act-btn" tabindex="-1"><span class="label-desktop">详情/反馈</span><span class="label-mobile">详情</span></button>
                <button type="button" class="tr-act-btn" tabindex="-1">复制</button>
                <button type="button" class="tr-act-btn" tabindex="-1">链接</button>
              </div>
            </div>
            <div class="tr-row">
              <div class="tr-left"><span class="tr-time">13:27 ↗</span></div>
              <div class="tr-body"><span class="tr-speaker" style="--sp-color:var(--c-jiaran);--sp-bg:var(--c-jiaran-bg);--sp-ink:var(--c-jiaran-ink);">嘉然</span>Hello，大家晚上好，这里是 A-SOUL 的嘉然 Diana，关注嘉然顿顿解馋，谢谢！</div>
              <div class="tr-actions">
                <button type="button" class="tr-act-btn" tabindex="-1"><span class="label-desktop">详情/反馈</span><span class="label-mobile">详情</span></button>
                <button type="button" class="tr-act-btn" tabindex="-1">复制</button>
                <button type="button" class="tr-act-btn" tabindex="-1">链接</button>
              </div>
            </div>
            <div class="tr-row">
              <div class="tr-left"><span class="tr-time">13:37 ↗</span></div>
              <div class="tr-body"><span class="tr-speaker" style="--sp-color:var(--c-beila);--sp-bg:var(--c-beila-bg);--sp-ink:var(--c-beila-ink);">贝拉</span>Hello，大家晚上好，这里是 A-SOUL 队长兼舞蹈担当贝拉，大家可以叫我的英文名 Bella。</div>
              <div class="tr-actions">
                <button type="button" class="tr-act-btn" tabindex="-1"><span class="label-desktop">详情/反馈</span><span class="label-mobile">详情</span></button>
                <button type="button" class="tr-act-btn" tabindex="-1">复制</button>
                <button type="button" class="tr-act-btn" tabindex="-1">链接</button>
              </div>
            </div>
          </div>
        </div>
      `,
    };
  }

  function enterResultsDemo(withExportActive, withSessionOverview) {
    if (demoStartedFromResults) {
      ensureDesktopSidebarExpanded();
      return;
    }
    const landing = document.getElementById("landingBoard");
    const results = document.getElementById("resultsSection");
    const hitList = document.getElementById("hitList");
    const outlinePanel = document.getElementById("sessionOutlinePanel");
    const summaryEl = document.getElementById("resultSummaryText");
    const mobileTip = document.getElementById("mobileExportTip");
    const idleView = document.getElementById("exportIdleView");
    const activeView = document.getElementById("exportActiveView");
    const countText = document.getElementById("exportCountText");
    const progressFill = document.getElementById("exportProgressFill");
    const dlCsv = document.getElementById("exportDownloadBtn");
    const dlXml = document.getElementById("exportDownloadXmlBtn");
    const clearSel = document.getElementById("exportClearSelBtn");

    if (!demoSnapshot) {
      demoSnapshot = {
        hitListHtml: hitList ? hitList.innerHTML : "",
        outlineHtml: outlinePanel ? outlinePanel.innerHTML : "",
        outlineHidden: outlinePanel ? outlinePanel.classList.contains("hidden") : true,
        summaryText: summaryEl ? summaryEl.textContent : "",
        mobileTipHidden: mobileTip ? mobileTip.classList.contains("hidden") : false,
        mobileTipEmpty: mobileTip ? mobileTip.classList.contains("is-empty") : false,
        idleHidden: idleView ? idleView.classList.contains("hidden") : false,
        activeHidden: activeView ? activeView.classList.contains("hidden") : true,
        countText: countText ? countText.textContent : "0",
        progressW: progressFill ? progressFill.style.width : "0%",
        dlCsvDisabled: dlCsv ? dlCsv.disabled : true,
        dlXmlDisabled: dlXml ? dlXml.disabled : true,
        clearDisabled: clearSel ? clearSel.disabled : true,
      };
    }

    if (landing) landing.classList.add("hidden");
    if (results) results.classList.remove("hidden");
    document.body.classList.add("is-results-view");
    document.body.classList.remove("is-desktop-sidebar-collapsed");
    if (summaryEl) {
      summaryEl.textContent = withSessionOverview
        ? "引导示例 · 展示「查本场」进入单场字幕一览后的紧凑阅读视图"
        : "引导示例 · 展示搜出结果后的完整功能（退出引导后自动恢复首页）";
    }
    const showExport = Boolean(withExportActive && !isMobile());
    if (withSessionOverview) {
      const demoOv = buildDemoSessionOverviewHtml();
      if (outlinePanel) {
        outlinePanel.innerHTML = demoOv.outline;
        outlinePanel.classList.remove("hidden");
      }
      if (hitList) hitList.innerHTML = demoOv.sheet;
    } else {
      if (outlinePanel) {
        outlinePanel.classList.add("hidden");
        outlinePanel.innerHTML = "";
      }
      if (hitList) hitList.innerHTML = buildDemoHitCardsHtml(showExport);
    }
    if (mobileTip) {
      mobileTip.classList.remove("hidden", "is-empty", "is-dismissing");
    }
    document.body.classList.toggle("is-export-mode", showExport);
    if (idleView) idleView.classList.toggle("hidden", showExport);
    if (activeView) activeView.classList.toggle("hidden", !showExport);
    if (countText) countText.textContent = showExport ? "2" : "0";
    if (progressFill) progressFill.style.width = showExport ? "12%" : "0%";
    if (dlCsv) dlCsv.disabled = !showExport;
    if (dlXml) dlXml.disabled = !showExport;
    if (clearSel) clearSel.disabled = !showExport;
  }

  function exitResultsDemo() {
    if (!demoSnapshot) return;
    const snap = demoSnapshot;
    demoSnapshot = null;
    const landing = document.getElementById("landingBoard");
    const results = document.getElementById("resultsSection");
    const hitList = document.getElementById("hitList");
    const outlinePanel = document.getElementById("sessionOutlinePanel");
    const summaryEl = document.getElementById("resultSummaryText");
    const mobileTip = document.getElementById("mobileExportTip");
    const idleView = document.getElementById("exportIdleView");
    const activeView = document.getElementById("exportActiveView");
    const countText = document.getElementById("exportCountText");
    const progressFill = document.getElementById("exportProgressFill");
    const dlCsv = document.getElementById("exportDownloadBtn");
    const dlXml = document.getElementById("exportDownloadXmlBtn");
    const clearSel = document.getElementById("exportClearSelBtn");

    document.body.classList.remove("is-results-view", "is-export-mode");
    if (landing) landing.classList.remove("hidden");
    if (results) results.classList.add("hidden");
    if (hitList) hitList.innerHTML = snap.hitListHtml;
    if (outlinePanel) {
      outlinePanel.innerHTML = snap.outlineHtml;
      outlinePanel.classList.toggle("hidden", snap.outlineHidden);
    }
    if (summaryEl) summaryEl.textContent = snap.summaryText;
    if (mobileTip) {
      mobileTip.classList.toggle("hidden", snap.mobileTipHidden);
      mobileTip.classList.toggle("is-empty", snap.mobileTipEmpty);
    }
    if (idleView) idleView.classList.toggle("hidden", snap.idleHidden);
    if (activeView) activeView.classList.toggle("hidden", snap.activeHidden);
    if (countText) countText.textContent = snap.countText;
    if (progressFill) progressFill.style.width = snap.progressW;
    if (dlCsv) dlCsv.disabled = snap.dlCsvDisabled;
    if (dlXml) dlXml.disabled = snap.dlXmlDisabled;
    if (clearSel) clearSel.disabled = snap.clearDisabled;
  }

  function buildSteps() {
    const mobile = isMobile();
    const inResults = demoStartedFromResults;
    const steps = [];

    steps.push({
      id: "welcome",
      kicker: "欢迎使用 · 新手引导",
      title: "30 秒上手枝江字幕检索",
      desc: "覆盖嘉然、贝拉、乃琳、向晚、心宜、思诺近 6 年直播回放精修字幕，支持毫秒级检索台词、声纹区分发言人、单场「字幕一览」速览、B 站原片空降与批量导出。",
      chips: ["完全免费 · 无广告", "Qwen3 + 官方融合字幕", "支持电脑与手机端"],
      target: null,
      showQaLink: true,
      beforeEnter: exitResultsDemo,
    });

    steps.push({
      id: "search",
      kicker: "核心检索",
      title: "输入台词、热梗或名场面",
      desc: "输入关键词回车即可毫秒定位精确时间点，支持空格分隔多词同时命中；默认开启「同音/别称模糊扩展」，如搜「小海诺」可同步命中「小海螺」。",
      chips: ["空格分隔多词", "同音与别称联查"],
      target: "#searchForm",
      placement: "bottom",
      beforeEnter: () => {
        exitResultsDemo();
        ensureDesktopSidebarExpanded();
      },
    });

    steps.push({
      id: "strips",
      kicker: "精准定位",
      title: "「直播间」与「声纹发言人」分开多选",
      desc: mobile
        ? "两行筛选条均支持左右滑动多选：上行按录播直播间筛选，下行按声纹模型区分实际发言人，双播/团播也能精准找到是谁说的话。"
        : "「直播间」按录播归属筛选，「发言人」按声纹自动区分是谁说的（单播默认本人），双播/团播也能精准锁定台词，均支持多选组合。",
      chips: mobile ? ["左右滑动多选", "团播精准定位"] : ["支持多选组合", "可勾选显示向晚"],
      target: ["#memberStrip", "#speakerStrip"],
      placement: inResults ? "right" : "bottom",
      beforeEnter: () => {
        exitResultsDemo();
        ensureDesktopSidebarExpanded();
      },
    });

    if (mobile) {
      steps.push({
        id: "mobile-filters",
        kicker: "进阶筛选",
        title: "更多筛选收在底部抽屉",
        desc: "点击「更多筛选」可按单播/双播/团播场景、起止日期、单个 BV 号、排序方式、每页条数与「显示向晚」精细缩小范围，界面更清爽。",
        chips: ["场景 · 日期 · BV号", "排序与模糊开关"],
        target: ".mobile-filter-actions",
        placement: "bottom",
        beforeEnter: exitResultsDemo,
      });
    } else {
      steps.push({
        id: "desktop-filters",
        kicker: "进阶筛选",
        title: "按场景、日期、BV 号与排序精细筛选",
        desc: "可进一步叠加单播/双播/团播场景、起止日期或限定单个 BV 号，并切换按发布日期/相关度排序、每页条数，以及同音模糊匹配开关。",
        chips: ["单播 / 双播 / 团播", "限定单个 BV 号", "相关度排序"],
        target: ["#sceneStrip", ".filters-bar"],
        placement: inResults ? "right" : "bottom",
        beforeEnter: () => {
          exitResultsDemo();
          ensureDesktopSidebarExpanded();
        },
      });
    }

    if (!inResults) {
      steps.push({
        id: "member-cards",
        kicker: "收录概览",
        title: "成员卡片直看各自最新录播",
        desc: mobile
          ? "首页下方成员色卡展示每位成员的字幕规模与最新已收录录播：点卡片可快速按该直播间筛选，点底部「最新」标题可直达 B 站原片。"
          : "首页下方每位成员卡片展示当前收录分 P、字幕条数与该成员最新一场已收录录播：点卡片可快速按该直播间筛选，点底部「最新」标题可直达 B 站原片。",
        chips: ["一眼看各人最新场次", "点击标题直达原片", "点击卡片快速筛选"],
        target: () => {
          if (isMobile()) {
            const firstRow = Array.from(document.querySelectorAll("#memberGrid .member-card")).slice(0, 2);
            if (firstRow.length) return firstRow;
          }
          return document.getElementById("memberGrid");
        },
        placement: "top",
        beforeEnter: exitResultsDemo,
      });
    }

    steps.push({
      id: "result-card",
      kicker: "搜出结果后",
      title: "看上下文、查本场、生成分享图与秒级空降",
      desc: mobile
        ? "搜出结果后以台词正文优先展示：每条卡片支持展开前后 25 秒上下文、「查本场」进入单场字幕一览、点「分享图」一键生成高清台词卡片发群，并唤起 B 站 App 秒级空降。"
        : "搜出结果后自动切为左侧筛选 + 右侧结果的宽屏双栏：每条卡片支持展开前后 25 秒上下文、「查本场」进入单场字幕一览、点「分享卡片」一键生成高清台词图发群，并秒级空降 B 站原片。",
      chips: ["前后 25 秒上下文", "一键生成分享图", "B 站秒级空降"],
      target: () => document.querySelector("#hitList .hit-card") || document.getElementById("resultsSection"),
      placement: "bottom",
      beforeEnter: () => enterResultsDemo(false, false),
    });

    steps.push({
      id: "session-overview",
      kicker: "单场速览 · 纠错互助",
      title: "单场「字幕一览」快速扫读与一键定位报错",
      desc: mobile
        ? "点「查本场」或输 BV 号进入单场，默认以每页 100 句「字幕一览」紧凑展示，顶部支持分 P 与每 10 分钟时间跳点直达。看到识别错字或想看详情时，点右侧「详情」即可一键定位到对应卡片报错或分享，卡片页也可点「回一览」原位返回。"
        : "点「查本场」或按 BV 号进入单场，默认进入每页 100 句的「字幕一览」紧凑逐句视图，顶部支持分 P 与每 10 分钟时间跳点直达。连续浏览更容易一眼发现语音识别错字，看到不对的地方点右侧「详情/反馈」即可直达对应卡片一键报错，卡片页也可点「回到一览」精准返回。",
      chips: ["每页 100 句速览", "分P与10分钟跳点", "详情/反馈 ⇄ 回到一览"],
      target: () => {
        const els = [
          document.getElementById("sessionOutlinePanel"),
          document.querySelector("#hitList .transcript-sheet"),
        ].filter(isElementVisible);
        return els.length ? els : document.getElementById("resultsSection");
      },
      placement: "bottom",
      beforeEnter: () => enterResultsDemo(false, true),
    });

    if (mobile) {
      steps.push({
        id: "mobile-export-guide",
        kicker: "批量导出说明",
        title: "需要批量导出 CSV / XML？可用电脑端",
        desc: "手机端主打轻量查词与 B 站 App 一键空降；如需跨页勾选多条台词批量本地导出 CSV 表格或剪辑软件 XML（单次最多 100 条），用电脑浏览器访问即可开启。",
        chips: ["单次最多 100 条", "电脑端支持 CSV / XML"],
        target: () => document.getElementById("mobileExportTip") || document.querySelector("#hitList .hit-actions"),
        placement: "bottom",
        beforeEnter: () => enterResultsDemo(false),
      });
    } else {
      steps.push({
        id: "desktop-export",
        kicker: "剪辑导出利器",
        title: "勾选结果本地导出 CSV / XML",
        desc: "点击左下角「选择并导出结果」后，结果卡左侧会出现勾选框（支持「全选当页」与跨页多选，最多 100 条），纯浏览器本地直接生成表格 CSV 或剪辑软件时间轴 XML；左侧筛选栏也可随时收起宽屏看结果。",
        chips: ["跨页勾选最多 100 条", "导出 CSV / XML", "左侧栏可收起"],
        target: "#desktopExportPanel",
        placement: "right",
        beforeEnter: () => {
          enterResultsDemo(true);
          const panel = document.getElementById("desktopExportPanel");
          if (panel) {
            const r = panel.getBoundingClientRect();
            if (r.bottom > window.innerHeight - 16 || r.top < getHeaderHeight()) {
              panel.scrollIntoView({ behavior: "smooth", block: "nearest" });
            }
          }
        },
      });
    }

    steps.push({
      id: "help-entry",
      kicker: "使用帮助与联动",
      title: "随时在「使用帮助」重看引导与 Q&A",
      desc: "顶栏「使用帮助」合并了本新手引导与常见 Q&A，随时点开即可在顶部重看引导或了解字幕融合原理；顶栏还可一键前往《枝江记账本》查看主播还债进度。",
      chips: ["顶栏随时重看", "合并 Q&A 说明", "联动枝江记账本"],
      target: "#qaBtn",
      placement: "bottom",
      beforeEnter: () => {
        exitResultsDemo();
        if (window.scrollY > 40) {
          window.scrollTo({ top: 0, behavior: "smooth" });
        }
      },
    });

    return steps;
  }

  let rootEl = null;
  let spotlightEl = null;
  let cardEl = null;
  let activeSteps = [];
  let currentIndex = -1;
  let isOpen = false;
  let rafId = 0;
  let closeTimer = 0;
  let autoStarted = false;

  function ensureDom() {
    if (rootEl) return;
    rootEl = document.createElement("div");
    rootEl.className = "zj-tour-root";
    rootEl.setAttribute("role", "dialog");
    rootEl.setAttribute("aria-modal", "true");
    rootEl.setAttribute("aria-labelledby", "zjTourTitle");
    rootEl.innerHTML = `
      <div class="zj-tour-blocker" data-tour-blocker></div>
      <div class="zj-tour-spotlight" aria-hidden="true"></div>
      <div class="zj-tour-card" tabindex="-1">
        <div class="zj-tour-spectrum" aria-hidden="true"></div>
        <div class="zj-tour-inner">
          <div class="zj-tour-head">
            <div class="zj-tour-badge-row">
              <span class="zj-tour-step-pill" data-tour-step-pill>1 / 6</span>
              <span class="zj-tour-kicker" data-tour-kicker></span>
            </div>
            <button type="button" class="zj-tour-close" data-tour-close aria-label="关闭功能引导" title="关闭（Esc）">×</button>
          </div>
          <h3 class="zj-tour-title" id="zjTourTitle" data-tour-title></h3>
          <p class="zj-tour-desc" data-tour-desc></p>
          <div class="zj-tour-chips" data-tour-chips></div>
          <button type="button" class="zj-tour-extra-link hidden" data-tour-open-qa>想了解字幕来源与常见问题？查看 Q&amp;A ›</button>
          <div class="zj-tour-foot">
            <div class="zj-tour-dots" data-tour-dots role="tablist" aria-label="引导步骤"></div>
            <div class="zj-tour-actions">
              <button type="button" class="zj-tour-btn zj-tour-btn-skip" data-tour-skip>跳过</button>
              <button type="button" class="zj-tour-btn" data-tour-prev>上一步</button>
              <button type="button" class="zj-tour-btn zj-tour-btn-primary" data-tour-next>下一步</button>
            </div>
          </div>
        </div>
      </div>
    `;
    document.body.appendChild(rootEl);
    spotlightEl = rootEl.querySelector(".zj-tour-spotlight");
    cardEl = rootEl.querySelector(".zj-tour-card");

    rootEl.querySelector("[data-tour-close]").addEventListener("click", () => close(true));
    rootEl.querySelector("[data-tour-skip]").addEventListener("click", () => close(true));
    rootEl.querySelector("[data-tour-prev]").addEventListener("click", () => goTo(currentIndex - 1));
    rootEl.querySelector("[data-tour-next]").addEventListener("click", () => {
      if (currentIndex >= activeSteps.length - 1) close(true);
      else goTo(currentIndex + 1);
    });
    rootEl.querySelector("[data-tour-open-qa]").addEventListener("click", () => {
      close(true);
      setTimeout(() => document.getElementById("qaBtn")?.click(), 180);
    });
  }

  function scrollTargetIntoView(elements, instant) {
    if (!elements.length) return;
    if (elements.some((el) => isFixedOrSticky(el))) return;
    const rect = getUnionRect(elements);
    if (!rect) return;
    const vh = window.innerHeight;
    const headerH = getHeaderHeight();
    const mobile = isMobile();
    const cardH = cardEl ? Math.ceil(cardEl.getBoundingClientRect().height || 0) : 0;
    const topSafe = headerH + 14;
    const bottomSafe = mobile
      ? Math.min(Math.max(cardH + 18, 250), Math.round(vh * 0.48))
      : 120;
    const visibleH = Math.max(120, vh - topSafe - bottomSafe);

    if (rect.top >= topSafe && rect.bottom <= vh - bottomSafe) return;

    let targetScrollY = window.scrollY + rect.top - topSafe;
    if (!mobile && rect.height < visibleH) {
      targetScrollY = window.scrollY + rect.top - Math.max(topSafe, (vh - rect.height) * 0.28);
    }
    targetScrollY = Math.max(0, Math.round(targetScrollY));
    window.scrollTo({ top: targetScrollY, behavior: instant ? "auto" : "smooth" });
  }

  function clampSpotRect(raw, pad) {
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const left = Math.max(4, raw.left - pad);
    const top = Math.max(4, raw.top - pad);
    const right = Math.min(vw - 4, raw.right + pad);
    const bottom = Math.min(vh - 4, raw.bottom + pad);
    return {
      left,
      top,
      right,
      bottom,
      width: Math.max(24, right - left),
      height: Math.max(24, bottom - top),
    };
  }

  function positionOverlay() {
    if (!isOpen || !rootEl || !cardEl) return;
    const step = activeSteps[currentIndex];
    if (!step) return;

    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const mobile = isMobile();
    const elements = resolveTargetElements(step.target);
    const rawRect = getUnionRect(elements);

    cardEl.classList.remove("is-mobile-bottom", "is-mobile-top");

    if (!rawRect) {
      rootEl.classList.remove("has-target");
      rootEl.classList.add("is-centered");
      const cardRect = cardEl.getBoundingClientRect();
      const left = Math.max(16, Math.round((vw - cardRect.width) / 2));
      const top = Math.max(16, Math.round((vh - cardRect.height) / 2));
      cardEl.style.left = `${left}px`;
      cardEl.style.top = `${top}px`;
      cardEl.style.bottom = "";
      return;
    }

    rootEl.classList.remove("is-centered");
    rootEl.classList.add("has-target");

    const pad = mobile ? 5 : 7;
    const spot = clampSpotRect(rawRect, pad);
    spotlightEl.style.left = `${Math.round(spot.left)}px`;
    spotlightEl.style.top = `${Math.round(spot.top)}px`;
    spotlightEl.style.width = `${Math.round(spot.width)}px`;
    spotlightEl.style.height = `${Math.round(spot.height)}px`;

    if (mobile) {
      const cardH = Math.ceil(cardEl.getBoundingClientRect().height || 240);
      const dockTop = spot.bottom > vh - cardH - 12 && spot.top > cardH + 20;
      cardEl.classList.add(dockTop ? "is-mobile-top" : "is-mobile-bottom");
      cardEl.style.left = "";
      cardEl.style.top = "";
      cardEl.style.bottom = "";
      return;
    }

    const cardRect = cardEl.getBoundingClientRect();
    const cw = cardRect.width || 376;
    const ch = cardRect.height || 210;
    const gap = 14;
    const margin = 16;

    const candidates = {
      bottom: {
        ok: spot.bottom + gap + ch <= vh - margin,
        top: spot.bottom + gap,
        left: spot.left + (spot.width - cw) / 2,
      },
      top: {
        ok: spot.top - gap - ch >= margin,
        top: spot.top - gap - ch,
        left: spot.left + (spot.width - cw) / 2,
      },
      right: {
        ok: spot.right + gap + cw <= vw - margin,
        top: spot.top + (spot.height - ch) / 2,
        left: spot.right + gap,
      },
      left: {
        ok: spot.left - gap - cw >= margin,
        top: spot.top + (spot.height - ch) / 2,
        left: spot.left - gap - cw,
      },
    };

    const pref = step.placement || "bottom";
    const order = [pref, "bottom", "right", "top", "left"];
    let chosen = null;
    for (const dir of order) {
      if (candidates[dir] && candidates[dir].ok) {
        chosen = candidates[dir];
        break;
      }
    }
    if (!chosen) {
      const spaceBelow = vh - spot.bottom;
      const spaceAbove = spot.top;
      chosen = spaceBelow >= spaceAbove
        ? { top: Math.min(vh - ch - margin, spot.bottom + gap), left: spot.left + (spot.width - cw) / 2 }
        : { top: Math.max(margin, spot.top - gap - ch), left: spot.left + (spot.width - cw) / 2 };
    }

    const finalLeft = Math.max(margin, Math.min(vw - cw - margin, Math.round(chosen.left)));
    const finalTop = Math.max(margin, Math.min(vh - ch - margin, Math.round(chosen.top)));
    cardEl.style.left = `${finalLeft}px`;
    cardEl.style.top = `${finalTop}px`;
    cardEl.style.bottom = "";
  }

  function schedulePosition() {
    if (!isOpen) return;
    if (rafId) cancelAnimationFrame(rafId);
    rafId = requestAnimationFrame(() => {
      rafId = 0;
      positionOverlay();
    });
  }

  function renderStep(index) {
    const step = activeSteps[index];
    if (!step) return;
    currentIndex = index;

    const wasResults = isResultsView();
    if (typeof step.beforeEnter === "function") {
      try { step.beforeEnter(); } catch (_) {}
    }
    const viewSwitched = wasResults !== isResultsView();

    rootEl.querySelector("[data-tour-step-pill]").textContent = `${index + 1} / ${activeSteps.length}`;
    rootEl.querySelector("[data-tour-kicker]").textContent = step.kicker || "";
    rootEl.querySelector("[data-tour-title]").textContent = step.title || "";
    rootEl.querySelector("[data-tour-desc]").textContent = step.desc || "";

    const chipsEl = rootEl.querySelector("[data-tour-chips]");
    chipsEl.innerHTML = (step.chips || [])
      .map((c) => `<span class="zj-tour-chip">${c}</span>`)
      .join("");
    chipsEl.classList.toggle("hidden", !(step.chips && step.chips.length));

    const qaLink = rootEl.querySelector("[data-tour-open-qa]");
    qaLink.classList.toggle("hidden", !step.showQaLink);

    const dotsEl = rootEl.querySelector("[data-tour-dots]");
    dotsEl.innerHTML = activeSteps
      .map((s, i) => `<button type="button" class="zj-tour-dot ${i === index ? "is-active" : ""}" data-tour-dot="${i}" aria-label="第 ${i + 1} 步：${s.title}"></button>`)
      .join("");
    dotsEl.querySelectorAll("[data-tour-dot]").forEach((dot) => {
      dot.addEventListener("click", () => goTo(Number(dot.dataset.tourDot)));
    });

    const isFirst = index === 0;
    const isLast = index === activeSteps.length - 1;
    rootEl.querySelector("[data-tour-prev]").classList.toggle("hidden", isFirst);
    rootEl.querySelector("[data-tour-skip]").classList.toggle("hidden", isLast);
    rootEl.querySelector("[data-tour-next]").textContent = isFirst ? "开始引导" : (isLast ? "开始检索" : "下一步");

    const elements = resolveTargetElements(step.target);
    scrollTargetIntoView(elements, viewSwitched);
    positionOverlay();
    requestAnimationFrame(() => {
      if (!isOpen || currentIndex !== index) return;
      const elNow = resolveTargetElements(step.target);
      if (elNow.length) scrollTargetIntoView(elNow, viewSwitched);
      positionOverlay();
    });
    setTimeout(schedulePosition, 120);
    setTimeout(schedulePosition, 340);
  }

  function goTo(index) {
    if (!isOpen) return;
    const nextIdx = Math.max(0, Math.min(activeSteps.length - 1, index));
    renderStep(nextIdx);
  }

  function onKeyDown(e) {
    if (!isOpen) return;
    if (e.key === "Escape") {
      e.preventDefault();
      e.stopImmediatePropagation();
      close(true);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      if (currentIndex >= activeSteps.length - 1) close(true);
      else goTo(currentIndex + 1);
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      if (currentIndex > 0) goTo(currentIndex - 1);
    }
  }

  function start() {
    closeOpenOverlays();
    ensureDom();
    if (closeTimer) {
      clearTimeout(closeTimer);
      closeTimer = 0;
    }
    demoStartedFromResults = isResultsView();
    activeSteps = buildSteps();
    if (!activeSteps.length) return;
    isOpen = true;
    rootEl.classList.remove("hidden", "is-closing");
    renderStep(0);
    requestAnimationFrame(() => {
      if (isOpen && rootEl) rootEl.classList.add("is-open");
      cardEl?.focus?.({ preventScroll: true });
    });
    window.addEventListener("scroll", schedulePosition, { passive: true });
    window.addEventListener("resize", schedulePosition, { passive: true });
    document.addEventListener("keydown", onKeyDown, true);
  }

  function close(saveSeen) {
    if (!isOpen || !rootEl) return;
    if (saveSeen !== false) markTourSeen();
    exitResultsDemo();
    isOpen = false;
    window.removeEventListener("scroll", schedulePosition);
    window.removeEventListener("resize", schedulePosition);
    document.removeEventListener("keydown", onKeyDown, true);
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
    rootEl.classList.remove("is-open");
    rootEl.classList.add("is-closing");
    closeTimer = setTimeout(() => {
      if (!isOpen && rootEl) {
        rootEl.classList.add("hidden");
        rootEl.classList.remove("is-closing", "has-target", "is-centered");
      }
      closeTimer = 0;
    }, 210);
  }

  function bindEntryButtons() {
    const startFromHelp = (e) => {
      if (e) e.preventDefault();
      start();
    };
    document.getElementById("footerHelpTourBtn")?.addEventListener("click", startFromHelp);
    document.getElementById("qaReplayTourBtn")?.addEventListener("click", startFromHelp);
  }

  function maybeAutoStart() {
    if (autoStarted) return;
    autoStarted = true;
    let forceTour = false;
    let isDeepLink = false;
    try {
      const sp = new URLSearchParams(window.location.search);
      forceTour = sp.get("tour") === "1";
      isDeepLink = Boolean((sp.get("bvid") || "").trim() || (sp.get("q") || "").trim());
    } catch (_) {}

    if (!forceTour && (hasSeenTour() || isDeepLink)) return;

    setTimeout(() => {
      if (isOpen || hasAnyBlockingModalOpen()) return;
      start();
    }, 520);
  }

  window.ZJTour = {
    start,
    close,
    isOpen: () => isOpen,
    reset: () => {
      try { localStorage.removeItem(STORAGE_KEY); } catch (_) {}
    },
  };

  document.addEventListener("DOMContentLoaded", () => {
    bindEntryButtons();
    maybeAutoStart();
  });
})();
