/**
 * 轻量纯前端 QR Code 生成器（ISO/IEC 18004 Byte Mode，纠错等级 M，支持 Version 1–8，最多 152 字节）。
 * 零外部依赖、不污染 Canvas，专供枝江字幕检索分享卡片离线绘制清晰可扫二维码。
 */
(function (global) {
  "use strict";

  // Version 1..8 (EC Level M): [totalCodewords, ecPerBlock, g1Blocks, g1Data, g2Blocks, g2Data, alignPos]
  const VER_INFO = [
    null,
    [26, 10, 1, 16, 0, 0, []],
    [44, 16, 1, 28, 0, 0, [6, 18]],
    [70, 26, 1, 44, 0, 0, [6, 22]],
    [100, 18, 2, 32, 0, 0, [6, 26]],
    [134, 24, 2, 43, 0, 0, [6, 30]],
    [172, 16, 4, 27, 0, 0, [6, 34]],
    [196, 18, 4, 31, 0, 0, [6, 22, 38]],
    [242, 22, 2, 38, 2, 39, [6, 24, 42]]
  ];

  // Format bits for EC Level M (00) + mask 0..7, pre-BCH + XOR 0x5412
  const FORMAT_M = [0x5412, 0x5125, 0x5E7C, 0x5B4B, 0x45F9, 0x40CE, 0x4F97, 0x4AA0];
  // Version info bits for Version 7, 8
  const VERSION_BITS = { 7: 0x07C94, 8: 0x085BC };

  const EXP = new Uint8Array(512);
  const LOG = new Uint8Array(256);
  (function initGF() {
    let x = 1;
    for (let i = 0; i < 255; i++) {
      EXP[i] = x;
      LOG[x] = i;
      x = (x << 1) ^ (x & 0x80 ? 0x11D : 0);
    }
    for (let i = 255; i < 512; i++) EXP[i] = EXP[i - 255];
  })();

  function gfMul(a, b) {
    return a && b ? EXP[LOG[a] + LOG[b]] : 0;
  }

  function rsGenerator(deg) {
    let poly = [1];
    for (let i = 0; i < deg; i++) {
      const next = new Array(poly.length + 1).fill(0);
      for (let j = 0; j < poly.length; j++) {
        next[j] ^= poly[j];
        next[j + 1] ^= gfMul(poly[j], EXP[i]);
      }
      poly = next;
    }
    return poly;
  }

  function rsEncode(data, ecLen) {
    const gen = rsGenerator(ecLen);
    const rem = new Array(ecLen).fill(0);
    for (let i = 0; i < data.length; i++) {
      const factor = data[i] ^ rem.shift();
      rem.push(0);
      if (factor !== 0) {
        for (let j = 0; j < ecLen; j++) rem[j] ^= gfMul(gen[j + 1], factor);
      }
    }
    return rem;
  }

  function toUtf8Bytes(str) {
    if (typeof TextEncoder !== "undefined") return Array.from(new TextEncoder().encode(str));
    const enc = unescape(encodeURIComponent(str));
    const out = [];
    for (let i = 0; i < enc.length; i++) out.push(enc.charCodeAt(i));
    return out;
  }

  function buildCodewords(bytes) {
    let ver = 1;
    for (; ver < VER_INFO.length; ver++) {
      const [, , b1, d1, b2, d2] = VER_INFO[ver];
      const cap = b1 * d1 + b2 * d2;
      if (bytes.length + 2 <= cap) break;
    }
    if (ver >= VER_INFO.length) throw new Error("QR payload too long");
    const [, ecLen, b1, d1, b2, d2] = VER_INFO[ver];
    const dataCap = b1 * d1 + b2 * d2;

    const bits = [];
    const pushBits = (val, n) => { for (let i = n - 1; i >= 0; i--) bits.push((val >> i) & 1); };
    pushBits(0b0100, 4); // Byte mode
    pushBits(bytes.length, 8);
    for (const b of bytes) pushBits(b, 8);
    pushBits(0, Math.min(4, dataCap * 8 - bits.length));
    while (bits.length % 8 !== 0) bits.push(0);

    const data = [];
    for (let i = 0; i < bits.length; i += 8) {
      let v = 0;
      for (let j = 0; j < 8; j++) v = (v << 1) | bits[i + j];
      data.push(v);
    }
    for (let p = 0; data.length < dataCap; p++) data.push(p % 2 === 0 ? 0xEC : 0x11);

    const blocks = [];
    let off = 0;
    for (let i = 0; i < b1; i++) { blocks.push(data.slice(off, off + d1)); off += d1; }
    for (let i = 0; i < b2; i++) { blocks.push(data.slice(off, off + d2)); off += d2; }
    const ecs = blocks.map((blk) => rsEncode(blk, ecLen));

    const out = [];
    const maxD = Math.max(d1, d2);
    for (let i = 0; i < maxD; i++) for (const blk of blocks) if (i < blk.length) out.push(blk[i]);
    for (let i = 0; i < ecLen; i++) for (const ec of ecs) out.push(ec[i]);
    return { ver, codewords: out };
  }

  function makeMatrix(text) {
    const { ver, codewords } = buildCodewords(toUtf8Bytes(String(text || "")));
    const size = ver * 4 + 17;
    const grid = Array.from({ length: size }, () => new Int8Array(size));
    const fixed = Array.from({ length: size }, () => new Uint8Array(size));

    const setMod = (r, c, val, isFixed) => {
      if (r < 0 || c < 0 || r >= size || c >= size) return;
      grid[r][c] = val ? 1 : 0;
      if (isFixed) fixed[r][c] = 1;
    };

    const drawFinder = (r0, c0) => {
      for (let dr = -1; dr <= 7; dr++) {
        for (let dc = -1; dc <= 7; dc++) {
          const on = dr >= 0 && dr <= 6 && dc >= 0 && dc <= 6 &&
            (dr === 0 || dr === 6 || dc === 0 || dc === 6 || (dr >= 2 && dr <= 4 && dc >= 2 && dc <= 4));
          setMod(r0 + dr, c0 + dc, on, true);
        }
      }
    };
    drawFinder(0, 0);
    drawFinder(0, size - 7);
    drawFinder(size - 7, 0);

    for (let i = 8; i < size - 8; i++) {
      setMod(6, i, i % 2 === 0, true);
      setMod(i, 6, i % 2 === 0, true);
    }
    setMod(size - 8, 8, 1, true);

    const aligns = VER_INFO[ver][6];
    for (const ar of aligns) {
      for (const ac of aligns) {
        if ((ar < 9 && ac < 9) || (ar < 9 && ac > size - 10) || (ar > size - 10 && ac < 9)) continue;
        for (let dr = -2; dr <= 2; dr++) {
          for (let dc = -2; dc <= 2; dc++) {
            setMod(ar + dr, ac + dc, Math.max(Math.abs(dr), Math.abs(dc)) !== 1, true);
          }
        }
      }
    }

    // Reserve format & version areas
    for (let i = 0; i < 9; i++) {
      if (i !== 6) { fixed[8][i] = 1; fixed[i][8] = 1; }
    }
    for (let i = 0; i < 8; i++) { fixed[8][size - 1 - i] = 1; fixed[size - 1 - i][8] = 1; }
    if (VERSION_BITS[ver]) {
      const vb = VERSION_BITS[ver];
      for (let i = 0; i < 18; i++) {
        const bit = (vb >> i) & 1;
        const r = Math.floor(i / 3), c = size - 11 + (i % 3);
        setMod(r, c, bit, true);
        setMod(c, r, bit, true);
      }
    }

    // Place data bits (mask 0: (r + c) % 2 === 0, plus try best mask)
    const raw = grid.map((row) => new Int8Array(row));
    let bitIdx = 0;
    const totalBits = codewords.length * 8;
    for (let col = size - 1; col > 0; col -= 2) {
      if (col === 6) col--;
      const up = (((size - 1 - col) >> 1) & 1) === 0;
      for (let step = 0; step < size; step++) {
        const r = up ? size - 1 - step : step;
        for (let dx = 0; dx < 2; dx++) {
          const c = col - dx;
          if (fixed[r][c]) continue;
          const b = bitIdx < totalBits ? ((codewords[bitIdx >> 3] >> (7 - (bitIdx & 7))) & 1) : 0;
          raw[r][c] = b;
          bitIdx++;
        }
      }
    }

    const maskFns = [
      (r, c) => (r + c) % 2 === 0,
      (r) => r % 2 === 0,
      (_, c) => c % 3 === 0,
      (r, c) => (r + c) % 3 === 0,
      (r, c) => (Math.floor(r / 2) + Math.floor(c / 3)) % 2 === 0,
      (r, c) => ((r * c) % 2 + (r * c) % 3) === 0,
      (r, c) => (((r * c) % 2 + (r * c) % 3) % 2) === 0,
      (r, c) => (((r + c) % 2 + (r * c) % 3) % 2) === 0
    ];

    let bestGrid = null, bestScore = Infinity;
    for (let m = 0; m < 8; m++) {
      const cand = raw.map((row) => new Int8Array(row));
      const fn = maskFns[m];
      for (let r = 0; r < size; r++) {
        for (let c = 0; c < size; c++) {
          if (!fixed[r][c] && fn(r, c)) cand[r][c] ^= 1;
        }
      }
      const fb = FORMAT_M[m];
      for (let i = 0; i < 15; i++) {
        const b = (fb >> i) & 1;
        if (i < 6) cand[i][8] = b;
        else if (i < 8) cand[i + 1][8] = b;
        else cand[size - 15 + i][8] = b;
        if (i < 8) cand[8][size - 1 - i] = b;
        else if (i < 9) cand[8][15 - i] = b;
        else cand[8][14 - i] = b;
      }
      // Simple penalty: balance + 2x2 blocks
      let dark = 0, blocks2 = 0;
      for (let r = 0; r < size; r++) {
        for (let c = 0; c < size; c++) {
          if (cand[r][c]) dark++;
          if (r + 1 < size && c + 1 < size) {
            const v = cand[r][c];
            if (cand[r][c + 1] === v && cand[r + 1][c] === v && cand[r + 1][c + 1] === v) blocks2++;
          }
        }
      }
      const score = blocks2 * 3 + Math.abs(dark * 100 / (size * size) - 50) * 2;
      if (score < bestScore) { bestScore = score; bestGrid = cand; }
    }
    return { size, modules: bestGrid };
  }

  global.ZhijiangQR = { makeMatrix };
})(window);
