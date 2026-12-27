/**
 * 枝江字幕检索 · 极简高质感台词分享卡片生成器（纯前端 Canvas 高清渲染 + 离线二维码）
 */
(function (global) {
  "use strict";

  const SPECTRUM = ["#E799B0", "#DB7D74", "#576690", "#9AC8E2", "#C93773", "#7252C0"];
  const MEMBER_PALETTE = {
    "嘉然": { color: "#E799B0", deep: "#9A3B5B", posterA: "#D97C98", posterB: "#8E3859", soft: "#FDF4F7" },
    "贝拉": { color: "#DB7D74", deep: "#9C3B32", posterA: "#D47269", posterB: "#8B3732", soft: "#FDF4F3" },
    "乃琳": { color: "#576690", deep: "#2E3A5E", posterA: "#4E5F8E", posterB: "#252F4E", soft: "#F2F4F9" },
    "向晚": { color: "#7CB5D6", deep: "#245C7A", posterA: "#5D9EC4", posterB: "#255778", soft: "#F1F8FC" },
    "心宜": { color: "#C93773", deep: "#8E204E", posterA: "#C43B74", posterB: "#781B45", soft: "#FCF0F5" },
    "思诺": { color: "#7252C0", deep: "#4B308E", posterA: "#7354BF", posterB: "#3E267A", soft: "#F5F2FC" }
  };
  const NO_LINE_START = new Set("，。！？、；：）》】」』”’.,!?;:)]}%~".split(""));
  const FONT_SANS = '"HarmonyOS Sans SC", "MiSans", "PingFang SC", "Noto Sans SC", "Source Han Sans SC", "DengXian", "Microsoft YaHei", system-ui, sans-serif';
  const FONT_SERIF = '"Noto Serif SC", "Source Han Serif SC", "Songti SC", "STZhongsong", "STSong", Georgia, serif';
  const FONT_MONO = '"JetBrains Mono", "Cascadia Mono", "SFMono-Regular", Consolas, monospace';

  function getPalette(name) {
    for (const key of Object.keys(MEMBER_PALETTE)) {
      if (name && name.includes(key)) return MEMBER_PALETTE[key];
    }
    return { color: "#576690", deep: "#2E3A5E", posterA: "#4E5F8E", posterB: "#252F4E", soft: "#F2F4F9" };
  }

  function hexToRgba(hex, alpha) {
    const h = String(hex || "#576690").replace("#", "");
    if (h.length !== 6) return `rgba(87,102,144,${alpha})`;
    return `rgba(${parseInt(h.slice(0, 2), 16)},${parseInt(h.slice(2, 4), 16)},${parseInt(h.slice(4, 6), 16)},${alpha})`;
  }

  function roundRectPath(ctx, x, y, w, h, r) {
    const rr = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rr, y);
    ctx.arcTo(x + w, y, x + w, y + h, rr);
    ctx.arcTo(x + w, y + h, x, y + h, rr);
    ctx.arcTo(x, y + h, x, y, rr);
    ctx.arcTo(x, y, x + w, y, rr);
    ctx.closePath();
  }

  function extractQueryTerms(query) {
    return String(query || "")
      .trim()
      .split(/\s+/)
      .filter((s) => s.length >= 1)
      .sort((a, b) => b.length - a.length);
  }

  function buildCharHighlightFlags(text, terms) {
    const flags = new Uint8Array(text.length);
    if (!terms.length) return flags;
    const lower = text.toLowerCase();
    for (const term of terms) {
      const tl = term.toLowerCase();
      let pos = 0;
      while ((pos = lower.indexOf(tl, pos)) !== -1) {
        for (let i = pos; i < pos + tl.length; i++) flags[i] = 1;
        pos += tl.length;
      }
    }
    return flags;
  }

  function wrapStyledText(ctx, text, maxW, terms, maxLines) {
    const clean = String(text || "").replace(/\r\n|\r|\n/g, " ").trim();
    const flags = buildCharHighlightFlags(clean, terms);
    const lines = [];
    let curChars = [], curFlags = [], curW = 0;
    for (let i = 0; i < clean.length; i++) {
      const ch = clean[i];
      const cw = ctx.measureText(ch).width;
      if (curChars.length > 0 && curW + cw > maxW && !NO_LINE_START.has(ch)) {
        lines.push({ text: curChars.join(""), flags: curFlags });
        curChars = [ch];
        curFlags = [flags[i]];
        curW = cw;
        if (maxLines && lines.length >= maxLines) break;
      } else {
        curChars.push(ch);
        curFlags.push(flags[i]);
        curW += cw;
      }
    }
    if (curChars.length && (!maxLines || lines.length < maxLines)) {
      lines.push({ text: curChars.join(""), flags: curFlags });
    } else if (maxLines && lines.length === maxLines && clean.length > lines.reduce((a, l) => a + l.text.length, 0)) {
      const last = lines[lines.length - 1];
      last.text = last.text.slice(0, Math.max(1, last.text.length - 1)) + "…";
      last.flags = last.flags.slice(0, last.text.length);
    }
    return lines;
  }

  function drawStyledLine(ctx, line, x, y, fontSize, normalColor, hlColor, underlineColor) {
    let cx = x;
    const text = line.text;
    const flags = line.flags;
    let i = 0;
    while (i < text.length) {
      const isHl = flags[i] === 1;
      let j = i + 1;
      while (j < text.length && (flags[j] === 1) === isHl) j++;
      const seg = text.slice(i, j);
      const sw = ctx.measureText(seg).width;
      if (isHl) {
        // 优雅的柔和底部荧光笔强调条（比硬块更好看）
        roundRectPath(ctx, cx - 2, y - fontSize * 0.16, sw + 4, fontSize * 0.28, 6);
        ctx.fillStyle = underlineColor;
        ctx.fill();
        ctx.fillStyle = hlColor;
      } else {
        ctx.fillStyle = normalColor;
      }
      ctx.fillText(seg, cx, y);
      cx += sw;
      i = j;
    }
  }

  function drawCompactQr(ctx, url, x, y, boxSize, fgColor) {
    if (!global.ZhijiangQR) return;
    let mat;
    try {
      mat = global.ZhijiangQR.makeMatrix(url);
    } catch (_) {
      mat = global.ZhijiangQR.makeMatrix("https://zjdb.mprlzy.top/");
    }
    roundRectPath(ctx, x, y, boxSize, boxSize, 10);
    ctx.fillStyle = "#FFFFFF";
    ctx.fill();
    ctx.strokeStyle = "rgba(28,33,46,0.08)";
    ctx.lineWidth = 1.5;
    ctx.stroke();
    const pad = 7;
    const cell = (boxSize - pad * 2) / mat.size;
    ctx.fillStyle = fgColor || "#181C26";
    for (let r = 0; r < mat.size; r++) {
      for (let c = 0; c < mat.size; c++) {
        if (mat.modules[r][c]) {
          ctx.fillRect(
            x + pad + c * cell,
            y + pad + r * cell,
            cell + 0.08,
            cell + 0.08
          );
        }
      }
    }
  }

  function buildQrTargetUrl(item, query) {
    const base = "https://zjdb.mprlzy.top/";
    const q = String(query || "").trim();
    if (q && q.length <= 18) {
      const u = `${base}?q=${encodeURIComponent(q)}`;
      if (u.length <= 105) return u;
    }
    if (item && item.bvid) return `${base}?bvid=${encodeURIComponent(item.bvid)}`;
    return base;
  }

  function formatShareStamp(dateObj) {
    const d = dateObj instanceof Date ? dateObj : new Date();
    const pad = (n) => String(n).padStart(2, "0");
    return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
  }

  function cleanLiveTitle(title, partTitle) {
    let raw = String(title || "").replace(/【直播回放】/g, "").replace(/\s+/g, " ").trim();
    if (partTitle && partTitle !== title && !raw.includes(partTitle)) {
      raw = `${raw} · ${partTitle}`;
    }
    return raw || "直播回放";
  }

  function renderShareCardCanvas(opts) {
    const item = opts.item;
    const theme = opts.theme || "light"; // light | dark | member
    const fontStyle = opts.fontStyle || "serif"; // serif | sans
    const quoteFontFamily = fontStyle === "sans" ? FONT_SANS : FONT_SERIF;
    const quoteWeight = fontStyle === "sans" ? "600" : "600";
    const showHighlight = opts.showHighlight !== false;
    const showContext = Boolean(opts.showContext && opts.contextRows && opts.contextRows.length);
    const showQr = opts.showQr !== false;
    const query = opts.query || "";

    const speaker = item.speaker_name || "";
    const room = item.up_name && !["A-SOUL", "unknown", "未知"].includes(item.up_name) ? item.up_name : "";
    const primaryName = speaker || room || "枝江";
    const pal = getPalette(primaryName);
    const terms = showHighlight ? extractQueryTerms(query) : [];

    // 精致杂志卡片尺寸（宽 900px，发群/手机预览比例最舒服）
    const W = 900;
    const padX = 64;
    const contentW = W - padX * 2;
    const mctx = document.createElement("canvas").getContext("2d");

    const len = (item.content || "").length;
    const mainFontSize = len <= 15 ? 46 : len <= 36 ? 40 : 35;
    const mainLineH = Math.round(mainFontSize * 1.62);
    mctx.font = `${quoteWeight} ${mainFontSize}px ${quoteFontFamily}`;
    const mainLines = wrapStyledText(mctx, item.content || "", contentW - (showContext ? 28 : 0), terms, 10);

    const beforeRows = [];
    const afterRows = [];
    if (showContext) {
      const idx = opts.contextRows.findIndex((r) => Number(r.id) === Number(item.id));
      const bSlice = idx > 0 ? opts.contextRows.slice(Math.max(0, idx - 2), idx) : [];
      const aSlice = idx >= 0 ? opts.contextRows.slice(idx + 1, idx + 3) : [];
      mctx.font = `400 24px ${FONT_SANS}`;
      for (const r of bSlice) {
        const pre = r.speaker_name && r.speaker_name !== primaryName ? `${r.speaker_name}：` : "";
        beforeRows.push(wrapStyledText(mctx, pre + (r.content || ""), contentW - 24, [], 2));
      }
      for (const r of aSlice) {
        const pre = r.speaker_name && r.speaker_name !== primaryName ? `${r.speaker_name}：` : "";
        afterRows.push(wrapStyledText(mctx, pre + (r.content || ""), contentW - 24, [], 2));
      }
    }

    const cleanTitle = cleanLiveTitle(item.title, item.part_title);
    const sourceLine = `《${cleanTitle}》 · ${item.bvid || ""} P${item.page || 1}`;
    mctx.font = `400 21px ${FONT_SANS}`;
    const srcLines = wrapStyledText(mctx, sourceLine, contentW, [], 2);

    // 紧凑优雅的高度计算：让台词占绝对视觉主体，底栏极简收窄
    const topMetaH = 96;
    const beforeH = beforeRows.reduce((a, ls) => a + ls.length * 35 + 10, 0) + (beforeRows.length ? 16 : 0);
    const quoteH = Math.max(112, mainLines.length * mainLineH + (showContext ? 24 : 36));
    const afterH = afterRows.reduce((a, ls) => a + ls.length * 35 + 10, 0) + (afterRows.length ? 18 : 0);
    const srcH = 26 + srcLines.length * 30;
    const footerH = showQr ? 128 : 112;
    const H = topMetaH + beforeH + quoteH + afterH + srcH + footerH + 54;

    const SCALE = 2.5; // 2250px 超清 Retina 分辨率，手机端放大与发群压缩后依然锐利
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(W * SCALE);
    canvas.height = Math.round(H * SCALE);
    const ctx = canvas.getContext("2d");
    ctx.scale(SCALE, SCALE);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";

    const isDark = theme === "dark";
    const isPoster = theme === "member";

    // 1. 画布背景（无套娃白框，整张即艺术卡片）
    if (isPoster) {
      const grad = ctx.createLinearGradient(0, 0, W * 0.85, H);
      grad.addColorStop(0, pal.posterA);
      grad.addColorStop(1, pal.posterB);
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, W, H);
      const glow = ctx.createRadialGradient(W * 0.15, H * 0.1, 10, W * 0.15, H * 0.1, 520);
      glow.addColorStop(0, "rgba(255,255,255,0.22)");
      glow.addColorStop(1, "rgba(255,255,255,0)");
      ctx.fillStyle = glow;
      ctx.fillRect(0, 0, W, H);
    } else if (isDark) {
      const grad = ctx.createLinearGradient(0, 0, 0, H);
      grad.addColorStop(0, "#151924");
      grad.addColorStop(1, "#0E111A");
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, W, H);
      const glow = ctx.createRadialGradient(W * 0.12, 80, 10, W * 0.12, 80, 480);
      glow.addColorStop(0, hexToRgba(pal.color, 0.22));
      glow.addColorStop(1, "rgba(0,0,0,0)");
      ctx.fillStyle = glow;
      ctx.fillRect(0, 0, W, H);
    } else {
      ctx.fillStyle = "#FCFBF9";
      ctx.fillRect(0, 0, W, H);
      const glow = ctx.createRadialGradient(W * 0.12, 60, 10, W * 0.12, 60, 480);
      glow.addColorStop(0, hexToRgba(pal.color, 0.15));
      glow.addColorStop(1, "rgba(255,255,255,0)");
      ctx.fillStyle = glow;
      ctx.fillRect(0, 0, W, H);
    }

    // 顶部极细 5px 应援色饰条（温柔点缀，不扎眼）
    ctx.fillStyle = isPoster ? "rgba(255,255,255,0.45)" : pal.color;
    ctx.fillRect(0, 0, W, 5);

    const inkMain = isPoster ? "#FFFFFF" : isDark ? "#F3F6FC" : "#1C212E";
    const inkSub = isPoster ? "rgba(255,255,255,0.82)" : isDark ? "rgba(226,232,245,0.68)" : "#616D82";
    const inkMuted = isPoster ? "rgba(255,255,255,0.62)" : isDark ? "rgba(180,192,216,0.48)" : "#8D97A9";
    const hlColor = isPoster ? "#FFFFFF" : isDark ? pal.color : pal.deep;
    const hlLine = isPoster ? "rgba(255,255,255,0.34)" : isDark ? hexToRgba(pal.color, 0.34) : hexToRgba(pal.color, 0.38);
    const divider = isPoster ? "rgba(255,255,255,0.18)" : isDark ? "rgba(255,255,255,0.09)" : "rgba(28,33,46,0.08)";

    // 2. 极简顶栏：色点 + 主播名 · 日期 · 时间戳
    let y = 66;
    ctx.beginPath();
    ctx.arc(padX + 6, y - 6, 5.5, 0, Math.PI * 2);
    ctx.fillStyle = isPoster ? "#FFFFFF" : pal.color;
    ctx.fill();

    const whoText = speaker && room && room !== speaker ? `${speaker}（${room}直播间）` : primaryName;
    ctx.font = `600 23px ${FONT_SANS}`;
    ctx.fillStyle = isPoster ? "#FFFFFF" : isDark ? pal.color : pal.deep;
    ctx.fillText(whoText, padX + 20, y + 2);

    const metaRight = [item.pub_date, item.start_hms].filter(Boolean).join("  ·  ");
    if (metaRight) {
      ctx.font = `500 20px ${FONT_MONO}`;
      ctx.fillStyle = inkMuted;
      const mw = ctx.measureText(metaRight).width;
      ctx.fillText(metaRight, W - padX - mw, y + 1);
    }

    y += 42;

    // 3. 可选前置上下文
    if (beforeRows.length) {
      ctx.font = `400 24px ${FONT_SANS}`;
      ctx.fillStyle = inkMuted;
      for (const ls of beforeRows) {
        for (const ln of ls) {
          ctx.fillText(ln.text, padX + 22, y + 24);
          y += 35;
        }
        y += 10;
      }
      y += 14;
    }

    // 4. 核心台词（整张图的绝对主角）
    if (showContext) {
      const barTop = y + 4;
      const barH = mainLines.length * mainLineH - 12;
      roundRectPath(ctx, padX, barTop, 5, Math.max(40, barH), 3);
      ctx.fillStyle = isPoster ? "#FFFFFF" : pal.color;
      ctx.fill();
    } else {
      ctx.font = `700 84px ${FONT_SERIF}`;
      ctx.fillStyle = isPoster ? "rgba(255,255,255,0.28)" : hexToRgba(pal.color, isDark ? 0.36 : 0.32);
      ctx.fillText("“", padX - 8, y + 54);
      y += 18;
    }

    ctx.font = `${quoteWeight} ${mainFontSize}px ${quoteFontFamily}`;
    for (const ln of mainLines) {
      y += mainLineH;
      drawStyledLine(ctx, ln, padX + (showContext ? 24 : 0), y - Math.round(mainLineH * 0.2), mainFontSize, inkMain, hlColor, hlLine);
    }

    y += showContext ? 16 : 22;

    // 5. 可选后置上下文
    if (afterRows.length) {
      y += 8;
      ctx.font = `400 24px ${FONT_SANS}`;
      ctx.fillStyle = inkMuted;
      for (const ls of afterRows) {
        for (const ln of ls) {
          ctx.fillText(ln.text, padX + 22, y + 24);
          y += 35;
        }
        y += 10;
      }
      y += 8;
    }

    // 6. 极简出处署名（无灰框，杂志引文风）
    y += 14;
    ctx.font = `400 21px ${FONT_SANS}`;
    ctx.fillStyle = inkSub;
    for (const ln of srcLines) {
      ctx.fillText(ln.text, padX, y + 18);
      y += 30;
    }

    // 7. 极克制超薄底栏（网站名 + 域名 + 分享时间 + 小字免责 + 精巧小二维码）
    const footTop = y + 34;
    ctx.strokeStyle = divider;
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.moveTo(padX, footTop);
    ctx.lineTo(W - padX, footTop);
    ctx.stroke();

    const qrSize = 88;
    const baseLine1 = footTop + 38;

    // 6 色微缩圆点排成一行
    SPECTRUM.forEach((c, idx) => {
      ctx.beginPath();
      ctx.arc(padX + 4 + idx * 10, baseLine1 - 7, 3.2, 0, Math.PI * 2);
      ctx.fillStyle = isPoster ? "rgba(255,255,255,0.85)" : c;
      ctx.fill();
    });

    ctx.font = `600 19px ${FONT_SANS}`;
    ctx.fillStyle = inkSub;
    ctx.fillText("枝江字幕检索", padX + 68, baseLine1);
    const brandW = ctx.measureText("枝江字幕检索").width;

    ctx.font = `500 18px ${FONT_MONO}`;
    ctx.fillStyle = isPoster ? "rgba(255,255,255,0.92)" : isDark ? pal.color : pal.deep;
    ctx.fillText("zjdb.mprlzy.top", padX + 68 + brandW + 14, baseLine1);

    ctx.font = `500 16.5px ${FONT_SANS}`;
    ctx.fillStyle = inkSub;
    const slogan = showQr
      ? "扫码搜同款 · 搜梗搜台词秒空降"
      : "搜梗搜台词秒空降 · 近 6 年直播回放语料库";
    ctx.fillText(slogan, padX, baseLine1 + 28);

    const stamp = formatShareStamp(opts.generatedAt);
    ctx.font = `400 14.5px ${FONT_SANS}`;
    ctx.fillStyle = inkMuted;
    ctx.fillText(`分享于 ${stamp} · AI/语音识别可能有误或更新，请以 B 站原片为准`, padX, baseLine1 + 54);

    if (showQr) {
      const qrUrl = buildQrTargetUrl(item, query);
      const qrX = W - padX - qrSize;
      const qrY = footTop + 16;
      drawCompactQr(ctx, qrUrl, qrX, qrY, qrSize, "#181E2C");
    }

    return canvas;
  }

  global.ZhijiangShareRenderer = { renderShareCardCanvas, buildQrTargetUrl };
})(window);


(function (global) {
  "use strict";

  let currentItem = null;
  let currentQuery = "";
  let currentTotalText = "574万+";
  let currentFetcher = null;
  let currentCloseFn = null;
  let contextCache = new Map();
  let lastCanvas = null;
  let initialized = false;

  const ui = {
    theme: "light",
    fontStyle: "serif",
    showHighlight: true,
    showContext: false,
    showQr: true
  };
  let webFontLoaded = false;

  function ensureWebSerifFont() {
    if (webFontLoaded) return;
    webFontLoaded = true;
    try {
      if (!document.getElementById("zj-share-serif-font")) {
        const link = document.createElement("link");
        link.id = "zj-share-serif-font";
        link.rel = "stylesheet";
        link.href = "https://fonts.loli.net/css2?family=Noto+Serif+SC:wght@600;700&display=swap";
        link.onload = () => {
          if (document.fonts && document.fonts.ready) {
            document.fonts.ready.then(() => rerender()).catch(() => {});
          }
        };
        document.head.appendChild(link);
      }
    } catch (_) {}
  }

  function el(id) {
    return document.getElementById(id);
  }

  function setStatus(msg, kind) {
    const s = el("shareCardStatus");
    if (!s) return;
    s.textContent = msg || "";
    s.className = "share-card-status" + (kind ? ` is-${kind}` : "");
  }

  function buildFilename(item) {
    const who = (item.speaker_name || item.up_name || "枝江").replace(/[\\/:*?"<>|\s]+/g, "_");
    const snippet = String(item.content || "台词").replace(/[\\/:*?"<>|\s]+/g, "").slice(0, 14) || "台词";
    return `枝江台词_${who}_${snippet}.png`;
  }

  function rerender() {
    if (!currentItem || !global.ZhijiangShareRenderer) return;
    const ctxRows = ui.showContext ? (contextCache.get(currentItem.id) || []) : [];
    const canvas = global.ZhijiangShareRenderer.renderShareCardCanvas({
      item: currentItem,
      query: currentQuery,
      theme: ui.theme,
      fontStyle: ui.fontStyle,
      showHighlight: ui.showHighlight,
      showContext: ui.showContext && ctxRows.length > 0,
      contextRows: ctxRows,
      showQr: ui.showQr,
      totalSubtitlesText: currentTotalText
    });
    lastCanvas = canvas;
    const img = el("shareCardPreviewImg");
    if (img) img.src = canvas.toDataURL("image/png");
  }

  async function ensureContextAndRender() {
    if (!currentItem) return;
    if (!ui.showContext) { setStatus(""); rerender(); return; }
    if (contextCache.has(currentItem.id)) { setStatus(""); rerender(); return; }
    if (typeof currentFetcher !== "function") { rerender(); return; }
    setStatus("正在拉取前后上下文…");
    try {
      const rows = await currentFetcher(currentItem);
      contextCache.set(currentItem.id, Array.isArray(rows) ? rows : []);
      setStatus(rows && rows.length ? "" : "该片段暂无更多前后上下文", rows && rows.length ? "" : "warn");
    } catch (_) {
      setStatus("拉取上下文失败，已展示单句卡片", "warn");
    }
    rerender();
  }

  function canvasToBlob(canvas) {
    return new Promise((resolve, reject) => {
      canvas.toBlob((blob) => (blob ? resolve(blob) : reject(new Error("生成图片失败"))), "image/png");
    });
  }

  function bindOnce() {
    if (initialized) return;
    initialized = true;
    const modal = el("shareCardModal");
    if (!modal) return;

    modal.querySelectorAll("[data-share-theme]").forEach((btn) => {
      btn.addEventListener("click", () => {
        ui.theme = btn.dataset.shareTheme || "light";
        modal.querySelectorAll("[data-share-theme]").forEach((b) => b.classList.toggle("is-active", b === btn));
        rerender();
      });
    });

    modal.querySelectorAll("[data-share-font]").forEach((btn) => {
      btn.addEventListener("click", () => {
        ui.fontStyle = btn.dataset.shareFont || "serif";
        modal.querySelectorAll("[data-share-font]").forEach((b) => b.classList.toggle("is-active", b === btn));
        rerender();
      });
    });

    const hlCb = el("shareOptHighlight");
    const ctxCb = el("shareOptContext");
    const qrCb = el("shareOptQr");
    if (hlCb) hlCb.addEventListener("change", () => { ui.showHighlight = hlCb.checked; rerender(); });
    if (ctxCb) ctxCb.addEventListener("change", () => { ui.showContext = ctxCb.checked; void ensureContextAndRender(); });
    if (qrCb) qrCb.addEventListener("change", () => { ui.showQr = qrCb.checked; rerender(); });

    const copyBtn = el("shareCardCopyImgBtn");
    if (copyBtn) {
      copyBtn.addEventListener("click", async () => {
        if (!lastCanvas) return;
        try {
          if (!navigator.clipboard || typeof window.ClipboardItem === "undefined") {
            throw new Error("当前浏览器不支持直接复制图片，请点击「保存 PNG」或长按图片保存");
          }
          const blob = await canvasToBlob(lastCanvas);
          await navigator.clipboard.write([new window.ClipboardItem({ "image/png": blob })]);
          setStatus("已复制高清卡片图，直接 Ctrl+V 即可发群/发评论！", "ok");
        } catch (err) {
          setStatus(err && err.message ? err.message : "复制失败，请点击「保存 PNG」", "warn");
        }
      });
    }

    const dlBtn = el("shareCardDownloadBtn");
    if (dlBtn) {
      dlBtn.addEventListener("click", () => {
        if (!lastCanvas || !currentItem) return;
        const a = document.createElement("a");
        a.href = lastCanvas.toDataURL("image/png");
        a.download = buildFilename(currentItem);
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        setStatus("已保存高清 PNG 分享卡片", "ok");
      });
    }

    const closeBtn = el("closeShareCardBtn");
    if (closeBtn) closeBtn.addEventListener("click", () => currentCloseFn && currentCloseFn(false));
  }

  function open(item, opts) {
    bindOnce();
    ensureWebSerifFont();
    currentItem = item;
    currentQuery = (opts && opts.query) || "";
    currentTotalText = (opts && opts.totalSubtitlesText) || "574万+";
    currentFetcher = (opts && opts.fetchContext) || null;
    currentCloseFn = (opts && opts.closeModal) || null;

    const isDarkDoc = document.documentElement.dataset.theme === "dark";
    ui.theme = isDarkDoc ? "dark" : "light";
    ui.showHighlight = Boolean(currentQuery.trim());
    ui.showContext = false;
    ui.showQr = true;

    const modal = el("shareCardModal");
    if (modal) {
      modal.querySelectorAll("[data-share-theme]").forEach((b) => b.classList.toggle("is-active", b.dataset.shareTheme === ui.theme));
    }
    const hlCb = el("shareOptHighlight");
    const ctxCb = el("shareOptContext");
    const qrCb = el("shareOptQr");
    if (hlCb) { hlCb.checked = ui.showHighlight; hlCb.disabled = !currentQuery.trim(); }
    if (ctxCb) ctxCb.checked = false;
    if (qrCb) qrCb.checked = true;

    setStatus("");
    rerender();
    if (opts && typeof opts.openModal === "function") opts.openModal();
  }

  global.ZhijiangShareCard = { open };
})(window);
