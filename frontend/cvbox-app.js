/* cvbox v2 SPA controller — Prism Glassmorphism, 5 views, live pastel overlay canvas & SVG charts */
(() => {
  const VIEWS = ["home", "inspect", "eval", "datagen", "archive"];
  const DEFECT_META = {
    wet: { label: "箱子潮湿", fill: "#A8D8FF", stroke: "#2584D8" },
    collapse: { label: "箱子扁塌/压塌", fill: "#D9C4FF", stroke: "#7C4DFF" },
    crush: { label: "箱子扁塌/压塌", fill: "#D9C4FF", stroke: "#7C4DFF" },
    tear: { label: "撕裂", fill: "#FFB9A8", stroke: "#E05A47" },
    hole: { label: "穿孔", fill: "#F7B7D2", stroke: "#C03974" },
    corner: { label: "边角破损", fill: "#FFE4A3", stroke: "#C98A1C" },
    open_seam: { label: "破损开缝", fill: "#FFCCB0", stroke: "#D96626" },
    abrasion: { label: "表面磨损", fill: "#CBD5E1", stroke: "#475569" },
    damage: { label: "破损区域", fill: "#FFB9A8", stroke: "#E05A47" },
    other: { label: "其他破损", fill: "#F4B8CC", stroke: "#BE185D" },
  };
  const GRADE_COLORS = {
    "完好": "#0f766e",
    "轻度": "#ca8a04",
    "中度": "#ea580c",
    "重度": "#dc2626",
  };

  let currentUser = null;
  let currentRecord = null;
  let currentOverlayAssets = null;
  let cachedV2Eval = null;
  let cachedAudit = null;

  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const pct = (v, digits = 1) => (typeof v === "number" && Number.isFinite(v) ? (v * 100).toFixed(digits) + "%" : "—");
  const num = (v, digits = 3) => (typeof v === "number" && Number.isFinite(v) ? v.toFixed(digits) : "—");

  async function api(url, options = {}) {
    const res = await fetch(url, options);
    if (res.status === 401) {
      location.replace("/login");
      throw new Error("未登录");
    }
    if (res.status === 204) return null;
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : `请求失败 (${res.status})`);
    return data;
  }

  /* ---------------- Theme & Navigation ---------------- */
  function syncThemeBtn() {
    const dark = document.documentElement.dataset.theme === "dark";
    const btn = $("theme-btn");
    if (btn) btn.textContent = dark ? "琉璃" : "暗夜";
  }
  function toggleTheme() {
    const root = document.documentElement;
    const next = root.dataset.theme === "dark" ? "light" : "dark";
    root.classList.add("theme-switching");
    root.dataset.theme = next;
    try { localStorage.setItem("cvbox_theme", next); } catch (e) {}
    syncThemeBtn();
    void root.offsetHeight;
    requestAnimationFrame(() => root.classList.remove("theme-switching"));
  }

  function routeView() {
    const raw = (location.hash || "#/home").replace(/^#\/?/, "").split("?")[0];
    const target = VIEWS.includes(raw) ? raw : "home";
    for (const v of VIEWS) {
      const sec = $("view-" + v);
      if (sec) sec.classList.toggle("on", v === target);
    }
    document.querySelectorAll("#navlinks a").forEach((a) => {
      a.classList.toggle("active", a.dataset.view === target);
    });
    window.scrollTo(0, 0);
    if (target === "home") loadHome();
    if (target === "inspect") ensureSamplesLoaded();
    if (target === "eval") loadEval();
    if (target === "datagen") loadDatagen();
    if (target === "archive") loadArchive();
  }

  /* ---------------- Native SVG Charts ---------------- */
  function renderVBarSvg(items, height = 165) {
    if (!items.length) return '<div class="empty-state">暂无统计数据</div>';
    const maxVal = Math.max(1, ...items.map((d) => d.value));
    const w = 440;
    const padL = 16, padR = 16, padT = 24, padB = 30;
    const plotH = height - padT - padB;
    const step = (w - padL - padR) / items.length;
    const barW = Math.min(48, step * 0.56);
    const bars = items.map((d, i) => {
      const cx = padL + step * (i + 0.5);
      const bh = Math.max(3, (d.value / maxVal) * plotH);
      const y = padT + plotH - bh;
      return `
        <rect x="${(cx - barW / 2).toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="6" fill="${esc(d.color || "#334155")}" opacity="0.88"/>
        <text x="${cx.toFixed(1)}" y="${(y - 6).toFixed(1)}" text-anchor="middle" font-size="11.5" font-weight="600" fill="currentColor" font-family="var(--font-num)">${esc(d.value)}</text>
        <text x="${cx.toFixed(1)}" y="${height - 10}" text-anchor="middle" font-size="12" fill="var(--sub)">${esc(d.label)}</text>
      `;
    }).join("");
    return `<svg viewBox="0 0 ${w} ${height}" style="width:100%;height:${height}px;display:block">
      <line x1="${padL}" y1="${padT + plotH}" x2="${w - padR}" y2="${padT + plotH}" stroke="var(--line-strong)" stroke-width="1"/>
      ${bars}
    </svg>`;
  }

  function renderHBarRows(items) {
    if (!items.length) return '<div class="empty-state">暂无数据</div>';
    const maxVal = Math.max(1e-6, ...items.map((d) => d.value));
    return items.map((d) => {
      const wPct = Math.max(2, Math.min(100, (d.value / maxVal) * 100));
      return `<div class="hrow">
        <span class="lb" title="${esc(d.label)}">${esc(d.label)}</span>
        <span class="bar"><i style="width:${wPct.toFixed(1)}%;background:${esc(d.color || "var(--bar)")}"></i></span>
        <span class="vl">${esc(d.text ?? d.value)}</span>
      </div>`;
    }).join("");
  }

  function renderRocSvg(curves) {
    const w = 480, h = 270;
    const pl = 44, pr = 18, pt = 18, pb = 38;
    const pw = w - pl - pr, ph = h - pt - pb;
    const sx = (x) => pl + x * pw;
    const sy = (y) => pt + (1 - y) * ph;

    const grid = [0, 0.25, 0.5, 0.75, 1.0].map((v) => `
      <line x1="${pl}" y1="${sy(v).toFixed(1)}" x2="${w - pr}" y2="${sy(v).toFixed(1)}" stroke="var(--line)" stroke-dasharray="3 3"/>
      <text x="${pl - 7}" y="${(sy(v) + 4).toFixed(1)}" text-anchor="end" font-size="10.5" fill="var(--sub)" font-family="var(--font-num)">${v.toFixed(2)}</text>
      <text x="${sx(v).toFixed(1)}" y="${h - 14}" text-anchor="middle" font-size="10.5" fill="var(--sub)" font-family="var(--font-num)">${v.toFixed(2)}</text>
    `).join("");

    const paths = curves.map((c) => {
      if (!c.points || !c.points.length) return "";
      const d = c.points.map((p, idx) => `${idx === 0 ? "M" : "L"}${sx(p.fpr).toFixed(1)},${sy(p.tpr).toFixed(1)}`).join(" ");
      return `<path d="${d}" fill="none" stroke="${esc(c.color)}" stroke-width="${c.primary ? 2.8 : 1.8}" stroke-dasharray="${c.dashed ? "5 4" : ""}" stroke-linecap="round"/>`;
    }).join("");

    const legH = curves.length * 18 + 10;
    const legW = 248;
    const legX = w - pr - legW - 8;
    const legY = pt + ph - legH - 8;
    const legend = curves.length
      ? `<g transform="translate(${legX}, ${legY})">
          <rect x="0" y="0" width="${legW}" height="${legH}" rx="6" fill="var(--card-solid)" fill-opacity="0.88" stroke="var(--line)"/>
          ${curves.map((c, i) => `
            <g transform="translate(8, ${7 + i * 18})">
              <line x1="0" y1="5" x2="18" y2="5" stroke="${esc(c.color)}" stroke-width="${c.primary ? 2.8 : 1.8}" stroke-dasharray="${c.dashed ? "4 3" : ""}"/>
              <text x="24" y="9" font-size="11" fill="var(--ink)" font-family="var(--font-body)">${esc(c.label)}</text>
            </g>
          `).join("")}
        </g>`
      : "";

    return `<svg viewBox="0 0 ${w} ${h}" style="width:100%;height:auto;max-height:290px;display:block">
      ${grid}
      <line x1="${pl}" y1="${sy(0)}" x2="${sx(1)}" y2="${sy(1)}" stroke="var(--sub)" stroke-width="1" stroke-dasharray="4 4" opacity="0.5"/>
      <rect x="${pl}" y="${pt}" width="${pw}" height="${ph}" fill="none" stroke="var(--line-strong)"/>
      ${paths}
      ${legend}
      <text x="${pl + pw / 2}" y="${h - 2}" text-anchor="middle" font-size="11" fill="var(--sub)">假阳性率 (FPR)</text>
      <text x="12" y="${pt + ph / 2}" text-anchor="middle" font-size="11" fill="var(--sub)" transform="rotate(-90 12 ${pt + ph / 2})">真阳性率 (TPR / Recall)</text>
    </svg>`;
  }

  /* ---------------- View 1: Home ---------------- */
  async function loadHome() {
    try {
      const [status, evalV2, archive, audit] = await Promise.all([
        api("/api/status").catch(() => ({})),
        api("/api/evaluation/v2-report").catch(() => null),
        api("/api/inspections?limit=200").catch(() => []),
        api("/api/evaluation/annotation-audit").catch(() => null),
      ]);
      cachedV2Eval = evalV2;
      cachedAudit = audit;

      const engBadge = $("nav-engine-badge");
      if (engBadge) {
        engBadge.textContent = status.v2_ready ? "双引擎 ONNX CPU 就绪" : "兼容模式";
        engBadge.className = "badge " + (status.v2_ready ? "ok" : "warn");
      }

      if (evalV2 && evalV2.available) {
        const b = evalV2.binary_strict85 || {};
        const g = evalV2.grading_test || {};
        const ov = evalV2.overlay_eval || {};
        const lat = evalV2.cpu_benchmark || {};
        $("kpi-auc").textContent = num(b.auc, 4);
        $("kpi-auc-sub").textContent = b.auc_ci95 ? `95% CI ${num(b.auc_ci95[0], 3)}–${num(b.auc_ci95[1], 3)} (旧基线 0.898)` : "Strict-85";
        $("kpi-qwk").textContent = num(g.qwk, 4);
        $("kpi-qwk-sub").textContent = `Macro-F1 ${num(g.macro_f1, 3)} · Acc ${pct(g.accuracy)}`;
        $("kpi-overlay").textContent = pct(ov.damaged_all_instances_rate, 1);
        $("kpi-overlay-sub").textContent = `按实例 ${pct(ov.damaged_instance_coverage_rate, 1)} · 至少1实例 ${pct(ov.damaged_any_coverage_rate, 1)} · 完好误覆 ${pct(ov.intact_false_overlay_rate, 1)}`;
        $("kpi-latency").textContent = lat.p95_ms ? `${lat.p95_ms.toFixed(1)} ms` : "—";
        $("kpi-latency-sub").textContent = `${lat.cpu_name || "Apple M5"} · P50 ${lat.p50_ms ? lat.p50_ms.toFixed(1) : "—"} ms`;

        const m = evalV2.models || {};
        $("card-seg-size").textContent = m.seg_mb ? `${m.seg_mb.toFixed(2)} MiB` : "—";
        $("card-seg-ms").textContent = lat.seg_p50_ms ? `P50 ${lat.seg_p50_ms.toFixed(1)} ms` : "ONNX FP32";
        $("card-insp-size").textContent = m.inspect_mb ? `${m.inspect_mb.toFixed(2)} MiB` : "—";
        $("card-insp-ms").textContent = lat.inspect_p50_ms ? `P50 ${lat.inspect_p50_ms.toFixed(1)} ms` : "ONNX FP32";
      }

      if (audit && audit.available) {
        $("card-audit-total").textContent = `${audit.glm53_v2_total_labeled} 张`;
        $("card-audit-neon").textContent = `Neon 盲审 ${audit.neon_medium_blind_reviewed} 张`;
        $("card-audit-qwk").textContent = audit.glm_vs_neon_qwk != null ? `QWK ${audit.glm_vs_neon_qwk}` : "";
      }

      $("card-db-badge").textContent = (status.storage_backend || "sqlite").toUpperCase();
      $("card-archive-total").textContent = String(archive.length || 0);
      const pending = archive.filter((r) => r.needs_review && !r.decision).length;
      const reflowed = archive.filter((r) => r.reflowed).length;
      $("card-pending-review").textContent = `待复核 ${pending}`;
      $("card-reflow-cnt").textContent = `已回流 ${reflowed}`;

      // Native SVG charts (prefer v4 full corpus from annotation-audit / dataset-curation)
      const gradeMap = { "完好": 0, "轻度": 0, "中度": 0, "重度": 0 };
      const defectMap = { wet: 0, collapse: 0, tear: 0, hole: 0, corner: 0, open_seam: 0, abrasion: 0 };
      if (audit && audit.available && audit.splits) {
        const gnames = { "0": "完好", "1": "轻度", "2": "中度", "3": "重度" };
        const fullG = audit.splits.full_corpus_grades;
        const fullD = audit.splits.full_corpus_defects_present;
        if (fullG && fullD) {
          for (const [k, v] of Object.entries(fullG)) if (gnames[k]) gradeMap[gnames[k]] = v;
          for (const [k, v] of Object.entries(fullD)) if (k in defectMap) defectMap[k] = v;
          $("home-grade-src").textContent = `v4 均衡全库 (${audit.splits.full_corpus_total ?? "—"} 张)`;
        } else {
          for (const sp of ["train_grades", "val_grades", "test_grades"]) {
            for (const [k, v] of Object.entries(audit.splits[sp] || {})) {
              if (gnames[k]) gradeMap[gnames[k]] += v;
            }
          }
          for (const sp of ["train_defects_present", "val_defects_present", "test_defects_present"]) {
            for (const [k, v] of Object.entries(audit.splits[sp] || {})) {
              if (k in defectMap) defectMap[k] += v;
            }
          }
          $("home-grade-src").textContent = "benchmark-v2 + damaged-pkg-v2 全量";
        }
      } else {
        for (const row of archive) {
          if (row.grade in gradeMap) gradeMap[row.grade] += 1;
          for (const t of row.damage_types || []) if (t in defectMap) defectMap[t] += 1;
        }
      }

      $("home-grade-chart").innerHTML = renderVBarSvg(
        Object.entries(gradeMap).map(([label, value]) => ({ label, value, color: GRADE_COLORS[label] }))
      );
      $("home-defect-chart").innerHTML = renderHBarRows(
        Object.entries(defectMap)
          .sort((a, b) => b[1] - a[1])
          .map(([k, v]) => ({
            label: DEFECT_META[k]?.label || k,
            value: v,
            color: DEFECT_META[k]?.stroke || "#334155",
          }))
      );
    } catch (e) {
      console.error("loadHome error:", e);
    }
  }

  /* ---------------- View 2: Inspect & Two-Tier Light-Color Canvas ---------------- */
  let samplesLoaded = false;
  async function ensureSamplesLoaded() {
    if (samplesLoaded) return;
    samplesLoaded = true;
    try {
      const list = await api("/api/samples");
      const host = $("sample-buttons");
      host.replaceChildren();
      for (const s of list) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "xbtn";
        btn.textContent = s.label;
        btn.onclick = () => runInspection({ sample_id: s.id });
        host.append(btn);
      }
    } catch (e) {}
  }

  let selectedUploadFile = null;

  async function prepareMobileUpload(file) {
    if (!file) return null;
    const okMime = /^(image\/jpeg|image\/png|image\/webp)$/i.test(file.type || "");
    // Small standard JPEG/PNG/WebP goes straight through; large phone photos or HEIC are auto-resized to <=1600px JPEG
    if (okMime && file.size <= 2.2 * 1024 * 1024) return file;
    try {
      let source = null;
      let w = 0, h = 0;
      if (typeof createImageBitmap === "function") {
        try {
          source = await createImageBitmap(file, { imageOrientation: "from-image" });
        } catch (_) {
          source = await createImageBitmap(file);
        }
        w = source.width;
        h = source.height;
      } else {
        const url = URL.createObjectURL(file);
        try {
          const img = new Image();
          img.src = url;
          await img.decode();
          source = img;
          w = img.naturalWidth || img.width;
          h = img.naturalHeight || img.height;
        } finally {
          URL.revokeObjectURL(url);
        }
      }
      if (!w || !h) return file;
      const maxSide = 1600;
      const scale = Math.min(1, maxSide / Math.max(w, h));
      const tw = Math.max(24, Math.round(w * scale));
      const th = Math.max(24, Math.round(h * scale));
      const canvas = document.createElement("canvas");
      canvas.width = tw;
      canvas.height = th;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(source, 0, 0, tw, th);
      if (source && typeof source.close === "function") source.close();
      const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.88));
      if (!blob) return file;
      const baseName = (file.name || "camera-box").replace(/\.[^.]+$/, "");
      return new File([blob], `${baseName}.jpg`, { type: "image/jpeg" });
    } catch (_) {
      return file;
    }
  }

  async function runInspection({ file = null, sample_id = null }) {
    const errEl = $("inspect-error");
    const submitBtn = $("inspect-submit");
    const camBtn = $("inspect-camera-btn");
    errEl.hidden = true;
    submitBtn.disabled = true;
    submitBtn.textContent = "正在推理…";
    if (camBtn) camBtn.classList.add("is-busy");
    try {
      const fd = new FormData();
      if (file) {
        const prepared = await prepareMobileUpload(file);
        fd.append("photo", prepared, prepared.name || "parcel.jpg");
      } else if (sample_id) {
        fd.append("sample_id", sample_id);
      } else {
        throw new Error("请先拍照、从相册选图或点击右上角样例。");
      }
      fd.append("size", $("inspect-size").value);
      fd.append("threshold", $("inspect-threshold").value);
      const record = await api("/api/inspections", { method: "POST", body: fd });
      await displayInspection(record);
      if (window.innerWidth <= 820) {
        $("inspect-result-area").scrollIntoView({ behavior: "smooth", block: "start" });
      }
    } catch (ex) {
      errEl.textContent = ex.message;
      errEl.hidden = false;
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = "开始双引擎检测";
      if (camBtn) camBtn.classList.remove("is-busy");
    }
  }

  async function decodeMaskPng(b64) {
    const img = new Image();
    img.src = "data:image/png;base64," + b64;
    await img.decode();
    return img;
  }

  async function displayInspection(record) {
    currentRecord = record;
    $("inspect-result-area").hidden = false;
    const imgUrl = `/api/inspections/${record.id}/image`;
    $("img-original").src = imgUrl;
    $("img-overlay-base").src = imgUrl;

    // Timing chip
    const tm = record.timing_ms || {};
    $("inspect-timing-chip").textContent =
      `引擎 ${record.engine} · 分割 ${tm.seg_onnx ?? record.model_ms ?? "—"} ms · 分类 ${tm.inspect_onnx ?? "—"} ms · 总计 ${record.pipeline_ms ?? "—"} ms`;

    // CORAL 4-level grading
    const gr = record.grading || {};
    const gName = gr.grade || record.grade || "完好";
    const gBadge = $("inspect-grade-badge");
    gBadge.textContent = gName + (gr.expected_severity != null ? ` · 期望分 ${gr.expected_severity}` : "");
    gBadge.className = "badge " + (gName === "完好" ? "ok" : gName === "轻度" ? "warn" : "bad");
    $("inspect-dmg-score").textContent = pct(record.damage_score, 1);
    $("inspect-area-pct").textContent = gr.damage_percent != null ? `${Number(gr.damage_percent).toFixed(2)}%` : "0.00%";

    const probs = gr.grade_probs || { "完好": gName === "完好" ? 1 : 0, "轻度": gName === "轻度" ? 1 : 0, "中度": gName === "中度" ? 1 : 0, "重度": gName === "重度" ? 1 : 0 };
    $("inspect-grade-probs").innerHTML = ["完好", "轻度", "中度", "重度"].map((label) => {
      const p = Number(probs[label] ?? 0);
      return `<div class="pbar-row">
        <span style="font-weight:${label === gName ? 700 : 500}">${label}</span>
        <div class="pbar-track"><div class="pbar-fill" style="width:${(p * 100).toFixed(1)}%;background:${GRADE_COLORS[label]}"></div></div>
        <span class="pbar-val">${(p * 100).toFixed(1)}%</span>
      </div>`;
    }).join("");

    // Wet & Collapse DL condition cards
    const wet = record.conditions?.wet || {};
    const col = record.conditions?.collapse || {};
    $("cond-wet-card").className = "cond-card" + (wet.detected ? " wet-on" : "");
    $("cond-wet-prob").textContent = wet.score != null ? `${(wet.score * 100).toFixed(1)}%` : "—";
    $("cond-wet-desc").textContent = wet.reason || (wet.detected ? "检出受潮" : "未见明显受潮");

    $("cond-collapse-card").className = "cond-card" + (col.detected ? " collapse-on" : "");
    $("cond-collapse-prob").textContent = col.score != null ? `${(col.score * 100).toFixed(1)}%` : "—";
    $("cond-collapse-desc").textContent = col.reason || (col.detected ? "检出扁塌" : "未见明显扁塌");

    // 7-class pills
    const pillsHost = $("inspect-defect-pills");
    const dscores = record.defect_scores || {};
    const activeSet = new Set(record.damage_types || []);
    pillsHost.innerHTML = Object.keys(dscores).length
      ? Object.entries(dscores).map(([k, sc]) => {
          const meta = DEFECT_META[k] || { label: k, stroke: "#475569" };
          const on = activeSet.has(k);
          return `<span class="badge ${on ? (k === "wet" ? "wet" : k === "collapse" ? "collapse" : "bad") : "neutral"}">${esc(meta.label)} ${(sc * 100).toFixed(0)}%</span>`;
        }).join("")
      : (record.damage_types || []).map((k) => `<span class="badge warn">${esc(DEFECT_META[k]?.label || k)}</span>`).join("");

    // Explainability concept attributions
    const exp = record.explainability;
    if (exp && Array.isArray(exp.concept_attributions)) {
      const rows = exp.concept_attributions.slice(0, 6).map((c) => ({
        label: c.label,
        value: Math.max(0.01, c.share_percent),
        text: `${c.share_percent.toFixed(1)}%`,
        color: c.color,
      }));
      if (typeof exp.structural_residual === "number") {
        rows.push({
          label: "结构范围残差",
          value: Math.max(0.01, Math.abs(exp.structural_residual) * 20),
          text: (exp.structural_residual >= 0 ? "+" : "") + exp.structural_residual.toFixed(2),
          color: "#64748b",
        });
      }
      $("inspect-explain-bars").innerHTML = renderHBarRows(rows);
      const ps = exp.prior_summary || {};
      $("inspect-prior-meta").textContent =
        `先验特征均值 · 水分亮度降 ${ps.moisture_lum_drop ?? "—"} · 色度偏移 ${ps.moisture_chroma_cue ?? "—"} · 折痕梯度 ${ps.crease_gradient_energy ?? "—"} · 光谱粗糙度 ${ps.spectral_roughness ?? "—"}`;
    } else {
      $("inspect-explain-bars").innerHTML = '<div class="notice">当前记录为旧版单模型结果，上传新图即可查看 Concept-Residual CORAL 概念归因。</div>';
      $("inspect-prior-meta").textContent = "";
    }

    // Localization status banner
    const locBanner = $("inspect-loc-banner");
    const locStatus = record.localization_status || "ok";
    locBanner.textContent = record.localization_note || record.review_reason || "浅色覆盖已渲染。";
    locBanner.className = "notice " + (locStatus === "insufficient_evidence" ? "warn" : locStatus === "intact" ? "ok" : "");

    // Regions chips
    const regHost = $("inspect-regions-list");
    regHost.innerHTML = (record.regions || []).map((r, idx) => {
      const tier = r.evidence_label || (r.evidence_tier === "heatmap_fallback" ? "疑似区域" : "分割区域");
      return `<span class="badge neutral" style="border-color:${esc(r.stroke_color || "#E05A47")}"><i class="swatch" style="background:${esc(r.color || "#FFB9A8")};border-color:${esc(r.stroke_color || "#E05A47")}"></i>#${idx + 1} ${esc(r.damage_type_label || "破损")} · ${esc(tier)} · ${Number(r.percent || 0).toFixed(1)}%</span>`;
    }).join("");

    // Handling plans
    $("inspect-plans").innerHTML = (record.handling_plans || []).map((p) => `
      <div class="plan-item" style="border-left-color:${esc(p.color || "#1d2433")}">
        <strong><span>${esc(p.label)}</span><span class="badge neutral">${esc(p.action)}</span></strong>
        <p>${esc(p.plan)}</p>
      </div>
    `).join("");

    // Manual review form state
    $("review-decision").value = record.decision || (record.status === "normal" ? "normal" : "damaged");
    $("review-save-msg").textContent = record.reflowed ? "该记录已人工确认并自动回流至训练集。" : "";
    const checkHost = $("review-type-checks");
    checkHost.innerHTML = ["wet", "collapse", "tear", "hole", "corner", "open_seam", "abrasion"].map((k) => `
      <label style="display:inline-flex;align-items:center;gap:4px;cursor:pointer">
        <input type="checkbox" name="rev-type" value="${k}" ${activeSet.has(k) ? "checked" : ""}> ${esc(DEFECT_META[k].label)}
      </label>
    `).join("");

    // Pre-decode overlay masks for instant interactive canvas redraw
    const parcelImg = record.parcel_mask_png ? await decodeMaskPng(record.parcel_mask_png).catch(() => null) : null;
    const regionImgs = await Promise.all(
      (record.regions || []).map(async (r, i) => ({
        index: i,
        region: r,
        img: r.mask_png ? await decodeMaskPng(r.mask_png).catch(() => null) : null,
      }))
    );
    currentOverlayAssets = { record, parcelImg, regionImgs };
    redrawOverlayCanvas();
  }

  function redrawOverlayCanvas() {
    if (!currentOverlayAssets) return;
    const { record, parcelImg, regionImgs } = currentOverlayAssets;
    const canvas = $("canvas-overlay");
    canvas.width = record.width || 640;
    canvas.height = record.height || 480;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const scaleOpacity = Number($("overlay-opacity-scale").value) / 100;
    $("overlay-opacity-label").textContent = `${Math.round(scaleOpacity * 100)}%`;

    const showParcel = $("layer-parcel").checked;
    const showSeg = $("layer-seg").checked;
    const showWet = $("layer-wet").checked;
    const showCol = $("layer-collapse").checked;
    const showLabels = $("layer-labels").checked;

    const tmp = document.createElement("canvas");
    const tctx = tmp.getContext("2d");

    // 1. Parcel soft outline wash
    if (showParcel && parcelImg) {
      tmp.width = canvas.width;
      tmp.height = canvas.height;
      tctx.clearRect(0, 0, tmp.width, tmp.height);
      tctx.drawImage(parcelImg, 0, 0, tmp.width, tmp.height);
      tctx.globalCompositeOperation = "source-in";
      tctx.fillStyle = "#10B981";
      tctx.fillRect(0, 0, tmp.width, tmp.height);
      tctx.globalCompositeOperation = "source-over";
      ctx.save();
      ctx.globalAlpha = 0.08 * scaleOpacity;
      ctx.drawImage(tmp, 0, 0);
      ctx.restore();
    }

    // 2. Draw Tier-2 heatmaps first, then Tier-1 seg masks on top
    const ordered = [...regionImgs].sort((a, b) =>
      (a.region.evidence_tier === "heatmap_fallback" ? 0 : 1) - (b.region.evidence_tier === "heatmap_fallback" ? 0 : 1)
    );
    const drawn = [];
    for (const item of ordered) {
      if (!item.img) continue;
      const r = item.region;
      const isSeg = r.evidence_tier !== "heatmap_fallback";
      if (isSeg && !showSeg) continue;
      if (!isSeg && r.damage_type === "wet" && !showWet) continue;
      if (!isSeg && r.damage_type === "collapse" && !showCol) continue;
      if (!isSeg && r.damage_type !== "wet" && r.damage_type !== "collapse" && !showSeg) continue;

      tmp.width = item.img.width;
      tmp.height = item.img.height;
      tctx.clearRect(0, 0, tmp.width, tmp.height);
      tctx.drawImage(item.img, 0, 0);
      tctx.globalCompositeOperation = "source-in";
      tctx.fillStyle = r.color || (isSeg ? "#FFB9A8" : "#A8D8FF");
      tctx.fillRect(0, 0, tmp.width, tmp.height);
      tctx.globalCompositeOperation = "source-over";

      ctx.save();
      const baseAlpha = Number(r.alpha ?? (isSeg ? 0.28 : 0.22));
      ctx.globalAlpha = Math.min(0.85, baseAlpha * scaleOpacity);
      ctx.drawImage(tmp, r.left || 0, r.top || 0);
      ctx.restore();
      drawn.push(item);
    }

    // 3. Crisp high-legibility numbered circular badges (matching archive PNG markers)
    if (showLabels && drawn.length) {
      const radius = Math.max(15, Math.min(26, Math.round(Math.min(canvas.width, canvas.height) / 30)));
      const fontSize = Math.max(13, Math.round(radius * 0.95));
      ctx.font = `700 ${fontSize}px -apple-system, "SF Mono", "PingFang SC", sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      for (const item of drawn) {
        const r = item.region;
        const [rawCx, rawCy] = r.centroid || [(r.left || 0) + item.img.width / 2, (r.top || 0) + item.img.height / 2];
        const cx = Math.max(radius + 4, Math.min(canvas.width - radius - 4, rawCx));
        const cy = Math.max(radius + 4, Math.min(canvas.height - radius - 4, rawCy));
        const stroke = r.stroke_color || "#E05A47";
        ctx.save();
        ctx.shadowColor = "rgba(0,0,0,0.28)";
        ctx.shadowBlur = 6;
        ctx.fillStyle = stroke;
        ctx.beginPath();
        ctx.arc(cx, cy, radius, 0, Math.PI * 2);
        ctx.fill();
        ctx.shadowBlur = 0;
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = Math.max(2, Math.round(radius * 0.14));
        ctx.stroke();
        ctx.fillStyle = "#ffffff";
        ctx.fillText(String(item.index + 1), cx, cy + 0.5);
        ctx.restore();
      }
      ctx.textAlign = "start";
    }
  }

  /* ---------------- View 3: Model Evaluation ---------------- */
  /* ---------------- View 3: Model Evaluation (Dual Cohort: test_v4 & Strict-85) ---------------- */
  let evalCohort = "v4";

  function renderEvalView(data) {
    const hasV4 = Boolean(data.binary_v4 && data.grading_v4);
    const useV4 = hasV4 && evalCohort === "v4";
    const b = useV4 ? data.binary_v4 : (data.binary_strict85 || {});
    const bS85 = data.binary_strict85 || {};
    const g = useV4 ? data.grading_v4 : (data.grading_strict85 || data.grading_test || {});
    const wc = data.wet_collapse_eval || {};
    const defs = data.defects_v4 || {};
    const ov = data.overlay_eval || {};
    const lat = data.cpu_benchmark || {};

    const btnV4 = $("cohort-btn-v4");
    const btnS85 = $("cohort-btn-s85");
    if (btnV4) {
      btnV4.classList.toggle("active", useV4);
      btnV4.disabled = !hasV4;
      if (hasV4) btnV4.textContent = `扩容均衡集 test_v4 (N=${data.binary_v4.samples})`;
    }
    if (btnS85) btnS85.classList.toggle("active", !useV4);

    if ($("eval-auc-title")) {
      $("eval-auc-title").textContent = useV4 ? `扩容独立集 test_v4 ROC-AUC` : `Strict-85 历史冻结集 ROC-AUC`;
    }
    $("eval-strict-auc").textContent = num(b.auc, 4);
    $("eval-strict-ci").textContent = useV4
      ? `95% CI ${b.auc_ci95 ? `${num(b.auc_ci95[0], 3)}–${num(b.auc_ci95[1], 3)}` : "—"} · F1 ${num(b.f1, 3)} | Strict-85 AUC ${num(bS85.auc, 4)}`
      : (b.auc_ci95
        ? `95% CI ${num(b.auc_ci95[0], 3)}–${num(b.auc_ci95[1], 3)} · F1 ${num(b.f1, 3)} (旧域路由 0.898)`
        : `F1 ${num(b.f1, 3)}`);
    $("eval-qwk").textContent = num(g.qwk, 4);
    $("eval-macro-f1").textContent = `Macro-F1 ${num(g.macro_f1, 3)} · Acc ${pct(g.accuracy, 1)} (N=${g.samples ?? "—"})`;

    const colReal = useV4 ? (defs.collapse || wc.collapse_real || {}) : (wc.collapse_real_strict85_only || wc.collapse_real || {});
    const wetReal = useV4 ? (defs.wet || wc.wet_real || {}) : (wc.wet_real_strict85_only || wc.wet_real || {});
    $("eval-collapse-f1").textContent = `${wetReal.f1 != null ? num(wetReal.f1, 3) : "—"} / ${colReal.f1 != null ? num(colReal.f1, 3) : "—"}`;
    $("eval-wet-info").textContent = `潮湿 ${wetReal.positives ?? 0} 正例 (${wetReal.status || "—"}) · 扁塌 ${colReal.positives ?? 0} 正例 (${colReal.status || "—"})`;
    $("eval-overlay-cov").textContent = pct(ov.damaged_all_instances_rate, 1);
    $("eval-overlay-fp").textContent = `按实例 ${pct(ov.damaged_instance_coverage_rate, 1)} · 至少1实例 ${pct(ov.damaged_any_coverage_rate, 1)} · 完好误覆 ${pct(ov.intact_false_overlay_rate, 1)}`;

    // Native SVG ROC Curves
    const curves = [];
    if (useV4 && b.roc_points?.length) {
      curves.push({ label: `cvbox v3 · test_v4 (N=${b.samples}, AUC=${num(b.auc, 4)})`, points: b.roc_points, color: "#0f766e", primary: true });
    }
    if (bS85.roc_points?.length) {
      curves.push({ label: `cvbox v3 · Strict-85 (AUC=${num(bS85.auc, 4)})`, points: bS85.roc_points, color: useV4 ? "#0284c7" : "#0f766e", primary: !useV4, dashed: useV4 });
    }
    if (data.legacy_baselines?.routed_85?.roc_points?.length) {
      curves.push({ label: `旧域路由基线 Strict-85 (AUC=${num(data.legacy_baselines.routed_85.auc, 4)})`, points: data.legacy_baselines.routed_85.roc_points, color: "#7C4DFF", dashed: true });
    }
    if (data.legacy_baselines?.onnx640_85?.roc_points?.length) {
      curves.push({ label: `旧 ONNX640 单模型 (AUC=${num(data.legacy_baselines.onnx640_85.auc, 4)})`, points: data.legacy_baselines.onnx640_85.roc_points, color: "#94a3b8", dashed: true });
    }
    if ($("eval-roc-title")) {
      $("eval-roc-title").textContent = useV4 ? `二分类 ROC 曲线对比（test_v4 N=${b.samples} + Strict-85 对照）` : "二分类 ROC 曲线对比（Strict-85 历史冻结集）";
    }
    $("eval-roc-svg").innerHTML = renderRocSvg(curves);
    $("eval-roc-note").textContent = useV4
      ? `扩容独立集 test_v4 共 N=${b.samples}（破损 ${b.positives} / 完好 ${b.negatives}），全部校准参数在独立验证集 val_v4 冻结，与训练池执行 SHA-256 + 8 向旋转 dHash≤8 严格零泄漏隔离。`
      : `严格冻结历史集 Strict-85 共 N=${b.samples ?? 85}（破损 ${b.positives ?? 51} / 完好 ${b.negatives ?? 34}），用于与旧版域路由基线 (0.8982) 同口径对比。`;

    // 4-Level Confusion Matrix
    const labels = ["完好", "轻度", "中度", "重度"];
    const mat = g.confusion_matrix || [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]];
    if ($("eval-cm-title")) {
      $("eval-cm-title").textContent = useV4 ? "四级严重程度混淆矩阵（扩容均衡集 test_v4）" : "四级严重程度混淆矩阵（历史冻结 Strict-85）";
    }
    $("eval-cm-n").textContent = `N = ${g.samples ?? 0} 张独立测试图`;
    $("eval-grade-matrix").innerHTML = `
      <div class="scroll"><table class="matrix-table">
        <thead><tr><th>真值 \\ 预测</th>${labels.map((l) => `<th>${l}</th>`).join("")}</tr></thead>
        <tbody>
          ${mat.map((row, i) => `<tr><th>${labels[i]}</th>${row.map((val, j) => `<td class="${i === j ? "matrix-diag" : ""}">${val}</td>`).join("")}</tr>`).join("")}
        </tbody>
      </table></div>`;

    if (g.per_class) {
      $("eval-grade-perclass").innerHTML = `<div class="pill-row">${labels.map((l, idx) => {
        const pc = g.per_class[String(idx)] || g.per_class[l] || {};
        return `<span class="badge neutral">${l} (n=${pc.support ?? 0}) · F1 ${num(pc.f1, 2)}</span>`;
      }).join("")}</div>`;
    }

    // Same-backbone ablation table
    const abl = (useV4 ? data.ablation : (data.ablation_strict85 || data.ablation)) || [];
    if ($("eval-ablation-badge")) {
      $("eval-ablation-badge").textContent = useV4 ? `test_v4 (N=${g.samples})` : `Strict-85 (N=${g.samples})`;
    }
    $("eval-ablation-rows").innerHTML = abl.map((row) => `
      <tr>
        <td><b>${esc(row.label)}</b></td>
        <td>${row.use_prior ? '<span class="badge ok">启用</span>' : '<span class="badge neutral">关闭</span>'}</td>
        <td>${row.use_coral ? '<span class="badge ok">启用</span>' : '<span class="badge neutral">4类CE</span>'}</td>
        <td>${row.use_heatmap ? '<span class="badge ok">两档回退</span>' : '<span class="badge neutral">仅分割</span>'}</td>
        <td class="num"><b>${num(row.qwk, 4)}</b>${row.delta_qwk != null ? ` <small style="color:var(--ok)">(${row.delta_qwk >= 0 ? "+" : ""}${row.delta_qwk.toFixed(4)})</small>` : ""}</td>
        <td class="num">${num(row.macro_f1, 4)}</td>
        <td class="num">${pct(row.accuracy, 1)}</td>
        <td class="num">${num(row.binary_auc, 4)}</td>
        <td class="num">${row.wet_auc != null ? num(row.wet_auc, 4) : "—"}</td>
        <td class="num">${esc(row.overlay_note || "—")}</td>
      </tr>
    `).join("");

    // All 7 Defects + Wet/Collapse table
    const order7 = [
      ["wet", "箱子潮湿 (wet)"],
      ["collapse", "箱子扁塌 (collapse)"],
      ["tear", "撕裂 (tear)"],
      ["hole", "穿孔 (hole)"],
      ["corner", "边角破损 (corner)"],
      ["open_seam", "破损开缝 (open_seam)"],
      ["abrasion", "表面磨损 (abrasion)"],
    ];
    let wcRows = [];
    if (useV4 && Object.keys(defs).length) {
      wcRows = order7
        .filter(([k]) => defs[k])
        .map(([k, label]) => ({ name: label, cohort: `独立真实集 test_v4`, ...defs[k] }));
    } else {
      wcRows = [
        { name: "箱子扁塌 (collapse)", cohort: "Strict-85 真实集", ...colReal },
        { name: "箱子潮湿 (wet)", cohort: "Strict-85 真实集", ...wetReal },
      ];
    }
    if (wc.wet_stress_test) {
      wcRows.push({ name: "箱子潮湿 (wet)", cohort: "物理水渍压力对照（非真实集）", ...wc.wet_stress_test });
    }
    $("eval-wet-collapse-rows").innerHTML = wcRows.map((r) => `
      <tr>
        <td><b>${esc(r.name)}</b></td>
        <td>${esc(r.cohort)}</td>
        <td class="num">${r.positives ?? 0} / ${r.negatives ?? 0}</td>
        <td class="num">${num(r.precision, 3)}</td>
        <td class="num">${num(r.recall, 3)}</td>
        <td class="num"><b>${num(r.f1, 3)}</b></td>
        <td class="num">${r.auc != null ? num(r.auc, 3) : "—"}</td>
        <td><span class="badge ${r.status === "达标" ? "ok" : r.status === "待验证" ? "warn" : "neutral"}">${esc(r.status || "实测")}</span></td>
      </tr>
    `).join("");

    // CPU Latency panel
    $("eval-cpu-bench").innerHTML = `
      <div class="statgrid" style="grid-template-columns:repeat(3,1fr);margin-bottom:12px">
        <div class="stat"><div class="n">${lat.p50_ms ? lat.p50_ms.toFixed(1) + " ms" : "—"}</div><div class="t">端到端暖机 P50</div></div>
        <div class="stat"><div class="n">${lat.p95_ms ? lat.p95_ms.toFixed(1) + " ms" : "—"}</div><div class="t">端到端暖机 P95</div></div>
        <div class="stat"><div class="n">${lat.threads ?? 4} 线程</div><div class="t">ONNX Runtime CPU</div></div>
      </div>
      <div class="notice ok" style="margin-bottom:8px">
        <b>实测主机：</b>${esc(lat.cpu_name || "Apple M5")}（预热 ${lat.warmup_runs ?? 30} 张，计时 ${lat.timed_runs ?? 200} 张，含解码 + 416 分割 + 先验提取 + 224 分类 + 浅色覆盖渲染）。
        拆分：分割 P50 ${lat.seg_p50_ms ?? "—"} ms · 先验 ${lat.prior_p50_ms ?? "—"} ms · 分类 ${lat.inspect_p50_ms ?? "—"} ms · 覆盖 ${lat.overlay_p50_ms ?? "—"} ms。
      </div>
      <div class="notice">
        <b>Intel Core i5-1240P (4P+8E, AVX2) 兼容状态：</b><span class="badge warn">实机待验证 · 架构全兼容</span><br>
        已锁定纯 CPU <code>CPUExecutionProvider</code>、默认 4 P-Core 线程、无 PyTorch 运行时依赖与静态 opset 17。在目标 i5-1240P 机器运行 <code>python -m scripts.benchmark_cpu</code> 即可一键复现完整 P50/P95 延迟表。
      </div>`;
  }

  async function loadEval() {
    try {
      const data = await api("/api/evaluation/v2-report");
      cachedV2Eval = data;
      if (!data || !data.available) {
        $("eval-roc-svg").innerHTML = '<div class="empty-state">评估报告尚未生成，请先运行离线训练与校准。</div>';
        return;
      }
      renderEvalView(data);
    } catch (e) {
      console.error("loadEval error:", e);
    }
  }

  /* ---------------- View 4: Data Generation, Training Data Showcase & Audit ---------------- */
  function renderSplitGradeSvg(splitGrades) {
    const groups = [
      { key: "train_v4", label: "训练集 train_v4" },
      { key: "val_v4", label: "验证集 val_v4" },
      { key: "test_v4", label: "独立集 test_v4" },
      { key: "strict_85", label: "冻结 Strict-85" },
    ].filter((g) => splitGrades && splitGrades[g.key]);
    if (!groups.length) return '<div class="empty-state">暂无划分数据</div>';

    const grades = ["完好", "轻度", "中度", "重度"];
    const w = 520, h = 215, pl = 38, pr = 12, pt = 24, pb = 38;
    const pw = w - pl - pr, ph = h - pt - pb;
    const maxV = Math.max(10, ...groups.flatMap((g) => grades.map((gr) => splitGrades[g.key][gr] || 0)));
    const grpW = pw / groups.length;
    const barW = Math.min(20, (grpW - 22) / 4);

    let bars = "";
    groups.forEach((grp, gi) => {
      const gx = pl + gi * grpW + (grpW - barW * 4 - 9) / 2;
      grades.forEach((gr, ki) => {
        const val = splitGrades[grp.key][gr] || 0;
        const bh = Math.max(2, (val / maxV) * ph);
        const x = gx + ki * (barW + 3);
        const y = pt + ph - bh;
        bars += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="3" fill="${GRADE_COLORS[gr]}" opacity="0.9"/>`;
        if (val > 0) {
          bars += `<text x="${(x + barW / 2).toFixed(1)}" y="${(y - 3).toFixed(1)}" text-anchor="middle" font-size="9" fill="var(--sub)" font-family="var(--font-num)">${val}</text>`;
        }
      });
      bars += `<text x="${(pl + gi * grpW + grpW / 2).toFixed(1)}" y="${h - 18}" text-anchor="middle" font-size="10.5" fill="var(--ink-2)">${esc(grp.label)}</text>`;
      bars += `<text x="${(pl + gi * grpW + grpW / 2).toFixed(1)}" y="${h - 5}" text-anchor="middle" font-size="9.5" fill="var(--sub)" font-family="var(--font-num)">N=${splitGrades[grp.key].total}</text>`;
    });

    const leg = grades.map((gr, i) => `
      <g transform="translate(${pl + i * 74}, 4)">
        <rect width="10" height="10" rx="2" fill="${GRADE_COLORS[gr]}"/>
        <text x="14" y="9" font-size="10.5" fill="var(--ink-2)">${gr}</text>
      </g>`).join("");

    return `<svg viewBox="0 0 ${w} ${h}" style="width:100%;height:auto;display:block">
      ${leg}
      <line x1="${pl}" y1="${pt + ph}" x2="${w - pr}" y2="${pt + ph}" stroke="var(--line-strong)"/>
      ${bars}
    </svg>`;
  }

  function renderDefectGrowthHtml(list) {
    if (!list || !list.length) return '<div class="empty-state">暂无类别对比数据</div>';
    const maxV = Math.max(1, ...list.map((x) => Math.max(x.v20_count || 0, x.v40_count || 0)));
    return list.map((x) => {
      const oldPct = Math.max(2, ((x.v20_count || 0) / maxV) * 100);
      const newPct = Math.max(3, ((x.v40_count || 0) / maxV) * 100);
      const col = DEFECT_META[x.code]?.stroke || "#0f766e";
      return `
        <div class="growth-row">
          <span style="text-align:right;color:var(--ink-2);font-weight:500">${esc(x.label)}</span>
          <div class="growth-bars" title="旧 v2.0: ${x.v20_count} 张 → 现 v4.0: ${x.v40_count} 张 (train ${x.train} / val ${x.val} / test ${x.test}) · 采样加权 ${x.sampler_boost}×">
            <div class="growth-track"><i style="width:${oldPct.toFixed(1)}%;background:var(--sub);opacity:.38"></i></div>
            <div class="growth-track"><i style="width:${newPct.toFixed(1)}%;background:${col}"></i></div>
          </div>
          <span class="growth-val">${x.v20_count} → <b style="color:var(--ink)">${x.v40_count}</b> <small style="color:var(--ok)">(${x.growth_x}×)</small></span>
        </div>`;
    }).join("");
  }

  async function loadDatagen() {
    try {
      const [audit, jobs, cur] = await Promise.all([
        api("/api/evaluation/annotation-audit").catch(() => null),
        api("/api/data-generation").catch(() => ({ items: [] })),
        api("/api/dataset-curation").catch(() => null),
      ]);

      // Render Training Data Showcase Panel
      if (cur && cur.kpis) {
        const k = cur.kpis;
        $("ds-kpi-total").textContent = `${k.corpus_total ?? 0} 张`;
        $("ds-kpi-total-sub").textContent = `${k.sources_count ?? 7} 大开源与实拍源聚合`;
        $("ds-kpi-train").textContent = `${k.train_total ?? 0} 张`;
        $("ds-kpi-split-sub").textContent = `val_v4 ${k.val_total ?? 0} · test_v4 ${k.test_v4_total ?? 0} · Strict-85 ${k.test_strict85_total ?? 85}`;
        $("ds-kpi-wet").textContent = `${k.real_wet_total ?? 0} 张`;
        $("ds-kpi-wet-sub").textContent = `较 v2.0 (10 张) 扩充 ${k.wet_growth_x ?? "—"}×`;
        $("ds-kpi-rare").textContent = `${k.mild_total ?? 0} / ${k.abrasion_total ?? 0}`;
        $("ds-kpi-rare-sub").textContent = `轻度 (1级) 与 表面磨损全库真实张数`;
        $("ds-split-grade-chart").innerHTML = renderSplitGradeSvg(cur.split_grades);
        $("ds-defect-growth-chart").innerHTML = renderDefectGrowthHtml(cur.defect_comparison);

        const sc = cur.showcase || [];
        $("dataset-showcase-grid").innerHTML = sc.length
          ? sc.map((item) => {
            const gCls = item.grade === "完好" ? "ok" : item.grade === "轻度" ? "warn" : "bad";
            const media = item.has_image && item.image_url
              ? `<img class="sc-thumb" src="${esc(item.image_url)}" alt="${esc(item.title)}" loading="lazy">`
              : `<div class="sc-placeholder">${esc(item.title)}<br><small style="font-weight:400;color:var(--sub)">（本地图片未随 Git 上传）</small></div>`;
            return `
              <div class="sc-card">
                ${media}
                <div class="sc-body">
                  <div class="sc-title"><span>${esc(item.title)}</span><span class="badge ${gCls}">${esc(item.grade)}</span></div>
                  <div class="pill-row">${(item.defects || []).map((d) => `<span class="badge neutral">${esc(d)}</span>`).join("") || '<span class="badge ok">无破损</span>'}</div>
                  <div class="sc-meta">来源：${esc(item.source)}</div>
                  <div class="sc-meta">${esc(item.note || "")}</div>
                </div>
              </div>`;
          }).join("")
          : '<div class="empty-state" style="grid-column:1/-1">暂无训练样例元数据。</div>';
      }

      if (audit && audit.available) {
        $("datagen-audit-summary").innerHTML = `
          <div class="statgrid" style="grid-template-columns:repeat(3,1fr);margin-bottom:10px">
            <div class="stat"><div class="n">${audit.glm53_v2_total_labeled}</div><div class="t">GLM-5.3-Flash 预标总量</div></div>
            <div class="stat"><div class="n">${audit.neon_medium_blind_reviewed}</div><div class="t">Neon 独立视觉核验</div></div>
            <div class="stat"><div class="n">${audit.glm_vs_neon_qwk ?? "—"}</div><div class="t">跨标注盲审 QWK</div></div>
          </div>`;
        $("datagen-audit-findings").innerHTML = (audit.key_findings || []).map((f) => `<div class="notice">${esc(f)}</div>`).join("");
      } else {
        $("datagen-audit-summary").innerHTML = '<div class="notice">等待盲审审计文件就绪。</div>';
      }

      $("datagen-model-badge").textContent = `${jobs.model || "glm-5.3-flash"} · ${jobs.prompt_version || "v2"}`;
      $("datagen-jobs-rows").innerHTML = (jobs.items || []).length
        ? jobs.items.map((j) => `
          <tr>
            <td class="num">${esc((j.created_at || "").slice(0, 16).replace("T", " "))}</td>
            <td><span class="badge ${j.status === "done" ? "ok" : "warn"}">${esc(j.status)}</span></td>
            <td class="num">${(j.items || []).length} 张</td>
            <td>
              <a class="xbtn" href="/api/data-generation/${j.id}/annotations" download="prelabels-${j.id}.json">JSON</a>
              ${(j.items || []).some((x) => x.exportable) ? `<a class="xbtn" href="/api/data-generation/${j.id}/verified.zip">多类YOLO</a>` : ""}
            </td>
          </tr>
        `).join("")
        : '<tr><td colspan="4" style="text-align:center;color:var(--sub)">尚无上传生成批次</td></tr>';

      if (cur) {
        const b = cur.balance || {};
        $("curation-balance-banner").textContent =
          `训练集 ${b.train_eligible_total ?? 0} 张（破损 ${b.damaged ?? 0} / 完好 ${b.intact ?? 0}，比值 ${b.imbalance_ratio ?? 1}:1）· 已严格隔离冻结集 ${b.excluded_frozen_benchmark ?? 0} 张 · 8 向去重拦截 ${b.excluded_duplicates ?? 0} 张 · 人工回流 ${cur.reflow?.total ?? 0} 张`;
        $("curation-source-rows").innerHTML = (cur.sources || []).map((s) => `
          <tr>
            <td><b>${esc(s.dataset)}</b></td>
            <td class="num">${s.total}</td>
            <td class="num">${s.damaged}</td>
            <td class="num">${s.intact}</td>
            <td class="num">${s.train_eligible}</td>
            <td class="num">${s.wet ?? "—"}</td>
            <td class="num">${s.mild ?? "—"}</td>
            <td class="num">${s.abrasion ?? "—"}</td>
            <td>${esc(s.annotation_type)}</td>
            <td style="color:var(--sub)">${esc(s.note)}</td>
          </tr>
        `).join("");
      }
    } catch (e) {
      console.error("loadDatagen error:", e);
    }
  }

  /* ---------------- View 5: Inspection Archive ---------------- */
  async function loadArchive() {
    const params = new URLSearchParams({ limit: "60" });
    const q = $("arch-q").value.trim();
    const g = $("arch-grade").value;
    const t = $("arch-type").value;
    const r = $("arch-review").value;
    if (q) params.set("q", q);
    if (g) params.set("grade", g);
    if (t) params.set("damage_type", t);
    if (r) params.set("review_state", r);

    const grid = $("archive-grid");
    try {
      const items = await api("/api/inspections?" + params.toString());
      if (!items.length) {
        grid.innerHTML = '<div class="empty-state" style="grid-column:1/-1">当前筛选条件下暂无质检档案，前往「智能质检台」发起检测即可自动入档。</div>';
        return;
      }
      grid.innerHTML = items.map((it) => {
        const grade = it.grade || "未分级";
        const gCls = grade === "完好" ? "ok" : grade === "轻度" ? "warn" : "bad";
        const pills = (it.damage_types || []).slice(0, 3).map((k) =>
          `<span class="badge ${k === "wet" ? "wet" : k === "collapse" ? "collapse" : "neutral"}">${esc(DEFECT_META[k]?.label || k)}</span>`
        ).join("");
        const thumb = it.has_mask ? `/api/inspections/${it.id}/mask` : `/api/inspections/${it.id}/image`;
        return `<div class="acard" onclick="window.cvbox.openArchiveDetail(${it.id})">
          <img src="${thumb}" alt="质检记录 #${it.id}" loading="lazy">
          <div class="ainfo">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:6px">
              <strong style="font-family:var(--font-num)">#${it.id}</strong>
              <span class="badge ${gCls}">${esc(grade)}</span>
            </div>
            <div class="pill-row">${pills || '<span class="badge ok">无缺陷</span>'}</div>
            <div style="font-size:11.5px;color:var(--sub);margin-top:auto;display:flex;justify-content:space-between">
              <span>${esc((it.created || "").slice(0, 16).replace("T", " "))}</span>
              <span>${it.decision ? "已复核" : (it.needs_review ? "待复核" : "自动通过")}</span>
            </div>
          </div>
        </div>`;
      }).join("");
    } catch (e) {
      grid.innerHTML = `<div class="notice bad">${esc(e.message)}</div>`;
    }
  }

  async function openArchiveDetail(id) {
    try {
      const rec = await api(`/api/inspections/${id}`);
      const gr = rec.grading || {};
      const body = `
        <div class="grid-2" style="margin-bottom:14px">
          <div class="img-frame"><span class="img-cap">原图</span><img src="/api/inspections/${rec.id}/image" alt="原图"></div>
          <div class="img-frame"><span class="img-cap">浅色覆盖留档</span><img src="/api/inspections/${rec.id}/mask" alt="覆盖图"></div>
        </div>
        <div class="tools" style="margin-bottom:12px">
          <span class="badge ${rec.grade === "完好" ? "ok" : "bad"}">分级：${esc(rec.grade || "未分级")}</span>
          <span class="badge neutral">破损概率：${pct(rec.damage_score, 1)}</span>
          <span class="badge neutral">可见面积：${gr.damage_percent != null ? Number(gr.damage_percent).toFixed(2) + "%" : "—"}</span>
          <span class="badge neutral">引擎：${esc(rec.engine || "—")}</span>
          ${rec.reviewer ? `<span class="badge ok">审核人：${esc(rec.reviewer)}</span>` : ""}
        </div>
        <div class="notice" style="margin-bottom:12px">${esc(rec.localization_note || rec.review_reason || "已存档")}</div>
        <div class="tools">
          <button class="btn btn-primary" type="button" onclick="window.cvbox.loadRecordIntoInspect(${rec.id})">在质检台打开并交互查看</button>
        </div>
      `;
      openModal(`质检档案 #${rec.id} · ${rec.source || ""}`, body);
    } catch (e) {
      openModal("加载失败", `<div class="notice bad">${esc(e.message)}</div>`);
    }
  }

  async function loadRecordIntoInspect(id) {
    closeModal();
    const rec = await api(`/api/inspections/${id}`);
    location.hash = "#/inspect";
    await displayInspection(rec);
  }

  /* ---------------- Account & System Settings Modal ---------------- */
  function openModal(title, html) {
    $("modal-title").textContent = title;
    $("modal-body").innerHTML = html;
    $("modal").hidden = false;
  }
  function closeModal() {
    $("modal").hidden = true;
  }

  async function openSettingsModal() {
    const [status, manifest] = await Promise.all([
      api("/api/status").catch(() => ({})),
      api("/api/evaluation/model-manifest").catch(() => null),
    ]);
    let usersHtml = "";
    if (currentUser && currentUser.permissions.includes("users")) {
      const users = await api("/api/access/users").catch(() => []);
      usersHtml = `
        <h3 style="margin:16px 0 8px;font-size:14px">账号与角色管理</h3>
        <div class="scroll" style="margin-bottom:10px">
          <table>
            <thead><tr><th>ID</th><th>账号</th><th>角色</th><th>操作</th></tr></thead>
            <tbody>${users.map((u) => `
              <tr>
                <td class="num">${u.id}</td>
                <td><b>${esc(u.username)}</b></td>
                <td><span class="badge neutral">${esc(u.role_label)}</span></td>
                <td>${u.username !== "admin" && u.id !== currentUser.id ? `<button class="xbtn danger" onclick="window.cvbox.deleteUser(${u.id})">删除</button>` : '<span style="color:var(--sub);font-size:12px">固定</span>'}</td>
              </tr>`).join("")}
            </tbody>
          </table>
        </div>
        <form id="add-user-form" class="tools">
          <input name="username" type="text" placeholder="新账号名" required>
          <input name="password" type="password" placeholder="密码（≥6位）" minlength="6" required>
          <select name="role"><option value="inspector">核验员</option><option value="viewer">查看员</option><option value="admin">管理员</option></select>
          <button class="btn btn-primary" type="submit">新增账号</button>
        </form>
        <div id="user-op-msg" style="font-size:12px;margin-top:6px;color:var(--ok)"></div>`;
    }

    const models = manifest?.models || {};
    const html = `
      <div class="tools" style="margin-bottom:12px">
        <span class="badge ok">当前登录：${esc(currentUser?.username)}（${esc(currentUser?.role_label)}）</span>
        <span class="badge neutral">数据库：${esc((status.storage_backend || "sqlite").toUpperCase())}</span>
        <span class="badge neutral">推理线程：${esc(status.ort_threads || 4)} 核 CPU</span>
      </div>
      <h3 style="margin:10px 0 8px;font-size:14px">发布模型清单（models/manifest.json）</h3>
      <div class="scroll">
        <table>
          <thead><tr><th>模型文件</th><th>输入规格</th><th>体积</th><th>SHA-256（前16位）</th></tr></thead>
          <tbody>
            <tr><td><code>cvbox-seg-v2-416.onnx</code></td><td class="num">416×416 RGB</td><td class="num">${models.seg?.bytes ? (models.seg.bytes / 1048576).toFixed(2) + " MB" : "—"}</td><td class="num">${esc((models.seg?.sha256 || "—").slice(0, 16))}</td></tr>
            <tr><td><code>cvbox-inspect-v2-224.onnx</code></td><td class="num">224×224 RGB + 4ch 先验</td><td class="num">${models.inspect?.bytes ? (models.inspect.bytes / 1048576).toFixed(2) + " MB" : "—"}</td><td class="num">${esc((models.inspect?.sha256 || "—").slice(0, 16))}</td></tr>
          </tbody>
        </table>
      </div>
      ${usersHtml}
    `;
    openModal("系统设置与账号管理", html);
    const form = $("add-user-form");
    if (form) {
      form.onsubmit = async (e) => {
        e.preventDefault();
        const fd = new FormData(form);
        try {
          await api("/api/access/users", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ username: fd.get("username"), password: fd.get("password"), role: fd.get("role") }),
          });
          openSettingsModal();
        } catch (ex) {
          $("user-op-msg").style.color = "var(--bad)";
          $("user-op-msg").textContent = ex.message;
        }
      };
    }
  }

  async function deleteUser(uid) {
    await api(`/api/access/users/${uid}`, { method: "DELETE" });
    openSettingsModal();
  }

  async function logout() {
    await fetch("/api/access/logout", { method: "POST" }).catch(() => {});
    location.replace("/login");
  }

  /* ---------------- Event Wiring ---------------- */
  function bindEvents() {
    const fileInput = $("inspect-file");
    const cameraInput = $("inspect-camera");
    const dropzone = $("inspect-dropzone");
    fileInput.addEventListener("change", () => {
      const f = fileInput.files[0];
      selectedUploadFile = f || null;
      $("inspect-file-label").textContent = f ? `已选：${f.name}（${(f.size / 1048576).toFixed(2)} MB）` : "从相册选择或拖拽纸箱照片（支持手机高清原图自动压缩）";
      if (f && window.innerWidth <= 820) {
        runInspection({ file: f });
      }
    });
    if (cameraInput) {
      cameraInput.addEventListener("change", async () => {
        const f = cameraInput.files[0];
        if (!f) return;
        selectedUploadFile = f;
        $("inspect-file-label").textContent = `已拍摄：${f.name || "手机实拍.jpg"}（${(f.size / 1048576).toFixed(2)} MB）· 自动检测中…`;
        await runInspection({ file: f });
        cameraInput.value = "";
      });
    }
    dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("drag"); });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("drag"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("drag");
      if (e.dataTransfer.files.length) {
        fileInput.files = e.dataTransfer.files;
        fileInput.dispatchEvent(new Event("change"));
      }
    });

    $("inspect-form").addEventListener("submit", (e) => {
      e.preventDefault();
      runInspection({ file: fileInput.files[0] || selectedUploadFile || null });
    });

    document.querySelectorAll("[data-cmp-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const m = btn.dataset.cmpMode;
        document.querySelectorAll("[data-cmp-mode]").forEach((b) => b.classList.toggle("active", b === btn));
        const stage = $("compare-stage");
        $("frame-original").hidden = m === "overlay";
        $("frame-overlay").hidden = m === "original";
        stage.classList.toggle("single", m !== "compare");
      });
    });

    window.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && !$("modal").hidden) closeModal();
    });

    for (const id of ["overlay-opacity-scale", "layer-parcel", "layer-seg", "layer-wet", "layer-collapse", "layer-labels"]) {
      $(id).addEventListener("input", redrawOverlayCanvas);
      $(id).addEventListener("change", redrawOverlayCanvas);
    }

    $("review-save-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      if (!currentRecord) return;
      const decision = $("review-decision").value;
      const types = [...document.querySelectorAll('input[name="rev-type"]:checked')].map((x) => x.value);
      try {
        const updated = await api(`/api/inspections/${currentRecord.id}/review`, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ decision, types }),
        });
        currentRecord = updated;
        $("review-save-msg").textContent = updated.reflowed
          ? "已保存人工复核结论，并自动回流扩充至 data/feedback-dataset。"
          : "已保存人工复核结论。";
      } catch (ex) {
        $("review-save-msg").style.color = "var(--bad)";
        $("review-save-msg").textContent = ex.message;
      }
    });

    // Data generation upload
    const dgFiles = $("datagen-files");
    dgFiles.addEventListener("change", () => {
      const n = dgFiles.files.length;
      $("datagen-files-label").textContent = n ? `已选 ${n} 张图片待批量生成预标` : "选择 1–20 张纸箱照片批量入库预标";
      $("datagen-start-btn").disabled = n === 0 || n > 20;
    });
    $("datagen-upload-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      if (!dgFiles.files.length) return;
      $("datagen-start-btn").disabled = true;
      $("datagen-status-msg").textContent = "正在提交批次…";
      try {
        const fd = new FormData();
        for (const f of dgFiles.files) fd.append("images", f);
        await api("/api/data-generation", { method: "POST", body: fd });
        $("datagen-status-msg").textContent = "批次已入队后台处理，正在执行双引擎 + GLM-5.3-Flash v2 预标…";
        dgFiles.value = "";
        loadDatagen();
      } catch (ex) {
        $("datagen-status-msg").textContent = ex.message;
      }
    });

    // Eval cohort toggle (test_v4 vs Strict-85)
    document.querySelectorAll("[data-eval-cohort]").forEach((btn) => {
      btn.addEventListener("click", () => {
        evalCohort = btn.dataset.evalCohort || "v4";
        if (cachedV2Eval && cachedV2Eval.available) renderEvalView(cachedV2Eval);
      });
    });

    window.addEventListener("hashchange", routeView);
  }

  /* ---------------- Bootstrap ---------------- */
  window.cvbox = {
    toggleTheme,
    logout,
    openSettingsModal,
    closeModal,
    loadArchive,
    openArchiveDetail,
    loadRecordIntoInspect,
    deleteUser,
  };

  syncThemeBtn();
  bindEvents();

  (async () => {
    try {
      currentUser = await api("/api/access/me");
      $("account-btn").textContent = `${currentUser.username} · ${currentUser.role_label}`;
      routeView();
    } catch (e) {
      // api() redirects to /login on 401
    }
  })();
})();
