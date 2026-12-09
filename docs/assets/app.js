/* BiPolicy-StS2 Interactive Project Page Runtime (Bilingual ZH / EN) */
(function () {
  const D = window.BIPOLICY_DATA;
  if (!D) return;

  const STATE = {
    lang: localStorage.getItem("bipolicy_lang") || "zh",
    chartMode: "winrate",
    cardSnap: "peak",
    cardFilter: "all",
    cardRarity: "ALL",
    cardSearch: "",
    cardSort: { key: "g_pr", dir: -1 },
  };

  const I18N = {
    zh: {
      nav_results: "评测曲线",
      nav_arch: "双网架构",
      nav_anatomy: "反事实解剖",
      nav_recipe: "训练配方",
      nav_cards: "贪心卡牌库",
      nav_infra: "六卡工程",
      nav_limits: "反思与边界",
      eyebrow: "SLAY THE SPIRE 2 · IRONCLAD ASCENSION 10 · DOUBLE-POLICY RL (ZERO SEARCH)",
      hero_title: "BiPolicy：面向《杀戮尖塔 2》的战斗-规划解耦双策略强化学习",
      hero_sub: "在不依赖任何树搜索（零 MCTS / 零前瞻）的纯神经网络策略下，将铁甲战士进阶 10（A10）在 2,000 固定种子基准（BPMON1）上的胜率从 79.5% 平台期推升至 87.00% 峰值（近 7 窗稳态 ~85.9%），第三幕双 Boss 条件通关率突破 93.6%。",
      btn_recipe: "查看 Step A→D 完整配方",
      btn_cards: "探索 87% 胜率铁甲卡牌库",
      btn_data: "原始数据 JSON",
      kpi1_lbl: "BPMON1 峰值胜率 (2,000 固定种子)",
      kpi2_lbl: "Step C+D 净增益 (配对 McNemar)",
      kpi3_lbl: "训练规模与 6×4090D 有效吞吐",
      kpi4_lbl: "纯策略推理（零搜索）",
      kpi4_val: "双网 6L×256",
      kpi4_sub: "C（战斗）+ P（局外规划）完全解耦，单次前向毫秒级决策",
      s1_eye: "SECTION 01 · FULL EVALUATION & TRAINING TRAJECTORY",
      s1_title: "全周期曲线：从 79.5% 平台期到 87.00% 峰值",
      s1_desc: "基于 2,000 颗固定种子（BPMON1，EMA 权重贪心评估）全程跟踪。Step C 与 Step D 的定向改动彻底打破了 v9452–v10861 的 80% 平台期，在完全相同的 2,000 种子上实现高度显著跃升（p < 0.0001）。悬停曲线任意点可查看精确分幕明细。",
      tab_wr: "总胜率 & 训练鸿沟",
      tab_a3: "第三幕双 Boss 死亡崩塌",
      tab_acts: "分幕条件通关率",
      tab_ppo: "PPO 熵与局内行为",
      mcnemar_title: "关键里程碑配对 McNemar 统计检验（同 2,000 固定种子）",
      th_milestone: "阶段对比",
      th_before: "起点",
      th_after: "终点",
      th_diff: "净增量",
      th_flips: "翻转 (+胜/-负)",
      th_zp: "z / p 值",
      s2_eye: "SECTION 02 · ARCHITECTURE & REPRESENTATION",
      s2_title: "为什么选择 Double-Policy（BiPolicy）架构？",
      s2_desc: "《杀戮尖塔 2》天然包含两个时间尺度与输入结构迥异的子问题：局内战斗（C，高频微操、手牌与敌人意图）和局外规划（P，低频长程信用分配、选牌/路线/商店/事件）。BiPolicy 将两者彻底解耦为两套独立的 6 层 d=256 Entity Transformer，各自对 Format-29 实体流做非对称裁剪，从而支持差异化采样温度、探索地板、梯度管理与离线练习配比。",
      s3_eye: "SECTION 03 · COUNTERFACTUAL FAILURE ANATOMY",
      s3_title: "先解剖、再动刀：v9732 全量零误差回放与 2,576 场反事实重滚",
      s3_desc: "在 79.55% 平台期（v9732），我们没有盲目调参，而是对 Act 3 双 Boss（435 局）与 Act 1 败局（304 局）做 100% 零误差只读复现，并在战前快照上换随机发牌种子重滚 8 次（共 2,576 场），把“构筑死局”“前期掉血损耗”与“微操方差”彻底拆开。",
      s4_eye: "SECTION 04 · THE COMPLETE TRAINING RECIPE (STEP A → D)",
      s4_title: "核心训练配方：驱动 +6.85 pp 突破的五项关键机制",
      s4_desc: "所有配方均以可复现 JSON（configs/cluster6-step*.json）与单元测试归档，支持热续训零价值跳变。",
      s5_eye: "SECTION 05 · EMA GREEDY CARD INTELLIGENCE EXPLORER",
      s5_title: "透视 87% 铁甲的大脑：在线评测内联 EMA Greedy 单卡统计",
      s5_desc: "通过在正常 2,000 种子评测中零额外推理开销地记录全部 25,000+ 次选牌界面，我们首次把“训练概率（Prob%）”与“实战贪心选取（EMA Greedy Pick%）”逐卡对齐，揭示了训练噪声稀释、分幕构筑节奏与 argmax 悬崖。",
      snap_peak: "峰值快照",
      snap_latest: "最新快照",
      f_all: "全部 80 卡",
      f_core: "核心大核 (≥50%)",
      f_a1: "一幕即战力 (A1≫A3)",
      f_scale: "二三幕引擎 (A3≫A1)",
      f_dilute: "训练被稀释 (G≫T)",
      f_phantom: "采样幻象 (T≫G)",
      f_watch: "Step C/D 追踪池",
      search_ph: "搜索卡牌英文或中文名...",
      th_card: "卡牌",
      th_rar: "稀有度",
      th_gpick: "Greedy 选取%",
      th_acts: "A1 / A2 / A3%",
      th_ghold: "持有率%",
      th_ghwr: "持有胜率",
      th_tnat: "训练 Prob%",
      th_gap: "G − T 差值",
      th_dadv: "MC dAdv",
      timeline_title: "EMA Greedy 选取率跨快照演变（v13878 → 最新，追踪 Step C 尾段与 Step D 消耗包影响）",
      s6_eye: "SECTION 06 · SYSTEMS & 6×4090D INFRASTRUCTURE",
      s6_title: "系统工程：从 3,710 到 5,328 dec/s 的六卡极致压榨",
      s6_desc: "在不改变任何数学语义（通过确定性 GPU 全状态/优化器/EMA/RNG 逐位相等验收）的前提下，我们将 6× RTX 4090D 吞吐提升 +43.6%，单次更新从 36.3s 压至 18.6s，彻底消除 GPU 气泡。",
      s7_eye: "SECTION 07 · HONEST NEGATIVE RESULTS & OPEN FRONTIERS",
      s7_title: "诚实记录：踩过的坑、负结果、自我更正与下一个天花板",
      s7_desc: "真正有价值的工程复盘同样记录走不通的路和被数据推翻的直觉——这些负结果直接定义了迈向 90%+ 的下一步架构方向。",
    },
    en: {
      nav_results: "Curves",
      nav_arch: "Architecture",
      nav_anatomy: "Counterfactuals",
      nav_recipe: "Recipe",
      nav_cards: "Card Explorer",
      nav_infra: "Systems",
      nav_limits: "Frontiers",
      eyebrow: "SLAY THE SPIRE 2 · IRONCLAD ASCENSION 10 · DOUBLE-POLICY RL (ZERO SEARCH)",
      hero_title: "BiPolicy: Decoupled Combat & Planning RL for Slay the Spire 2",
      hero_sub: "A pure neural policy (zero MCTS / zero lookahead) for Ironclad Ascension 10 that broke through the 79.5% plateau to reach an 87.00% peak on the 2,000-seed BPMON1 benchmark (~85.9% steady across the last 7 snapshots), lifting Act 3 Double-Boss conditional clear rate above 93.6%.",
      btn_recipe: "Explore Step A→D Recipe",
      btn_cards: "Inspect 87% Card Brain",
      btn_data: "Raw JSON Data",
      kpi1_lbl: "Peak BPMON1 Win Rate (2,000 Fixed Seeds)",
      kpi2_lbl: "Step C+D Net Gain (Paired McNemar)",
      kpi3_lbl: "Scale & 6×4090D Throughput",
      kpi4_lbl: "Pure Policy (Zero Search)",
      kpi4_val: "Dual 6L×256",
      kpi4_sub: "Decoupled C (Combat) + P (Planner), single-pass millisecond inference",
      s1_eye: "SECTION 01 · FULL EVALUATION & TRAINING TRAJECTORY",
      s1_title: "Full Trajectory: Breaking the 79.5% Plateau to 87.00% Peak",
      s1_desc: "Evaluated on 2,000 fixed BPMON1 seeds (EMA greedy weights) across 73+ checkpoints. Targeted Step C & Step D interventions shattered the v9452–v10861 plateau with high paired statistical significance (p < 0.0001). Hover any point for exact per-act breakdowns.",
      tab_wr: "Win Rate & Train Gap",
      tab_a3: "Act 3 Double-Boss Collapse",
      tab_acts: "Per-Act Survival",
      tab_ppo: "PPO Entropy & Macros",
      mcnemar_title: "Paired McNemar Significance Tests (Identical 2,000-Seed Panel)",
      th_milestone: "Comparison",
      th_before: "Baseline",
      th_after: "Target",
      th_diff: "Net Delta",
      th_flips: "Flips (+Won/-Lost)",
      th_zp: "z / p-value",
      s2_eye: "SECTION 02 · ARCHITECTURE & REPRESENTATION",
      s2_title: "Why a Decoupled Double-Policy (BiPolicy) Architecture?",
      s2_desc: "Slay the Spire 2 naturally splits into two regimes with distinct horizons and observation structure: high-frequency Combat micro (C) and long-horizon out-of-combat Planning (P: drafts, map routing, shops, events). BiPolicy uses two independent 6-layer d=256 Entity Transformers over shared Format-29 tokens with role-specific pruning, enabling independent temperature schedules, exploration floors, gradient controls, and targeted combat practice.",
      s3_eye: "SECTION 03 · COUNTERFACTUAL FAILURE ANATOMY",
      s3_title: "Diagnose Before Tuning: Zero-Mismatch Replays & 2,576 Counterfactual Rerolls",
      s3_desc: "At the 79.55% plateau (v9732), instead of blind hyperparameter sweeps, we ran exact zero-mismatch replays of Act 3 Double-Boss (435 runs) and Act 1 losses (304 runs) plus 8× RNG-rerolled counterfactuals (2,576 fights total) to separate unwinnable decks, Boss 1 attrition, and combat execution variance.",
      s4_eye: "SECTION 04 · THE COMPLETE TRAINING RECIPE (STEP A → D)",
      s4_title: "The Training Recipe: Five Key Mechanisms Behind the +6.85 pp Leap",
      s4_desc: "Every intervention is archived as reproducible JSON recipes (configs/cluster6-step*.json) and unit tests, engineered for zero-shock warm resumption.",
      s5_eye: "SECTION 05 · EMA GREEDY CARD INTELLIGENCE EXPLORER",
      s5_title: "Inside an 87% Ironclad Brain: Inline EMA Greedy Card Telemetry",
      s5_desc: "By logging all 25,000+ card reward slates inline during normal 2,000-seed evaluation with zero extra model forward passes, we aligned Training Prob% against real EMA Greedy Pick% across all 80 Ironclad cards—exposing training noise dilution, act-sensitive drafting, and argmax cliffs.",
      snap_peak: "Peak Snapshot",
      snap_latest: "Latest Snapshot",
      f_all: "All 80 Cards",
      f_core: "Core Picks (≥50%)",
      f_a1: "Act 1 Frontload (A1≫A3)",
      f_scale: "Act 2–3 Engines (A3≫A1)",
      f_dilute: "Diluted in Train (G≫T)",
      f_phantom: "Sampling Phantoms (T≫G)",
      f_watch: "Step C/D Watchlist",
      search_ph: "Filter by card name...",
      th_card: "Card",
      th_rar: "Rarity",
      th_gpick: "Greedy Pick%",
      th_acts: "A1 / A2 / A3%",
      th_ghold: "Hold%",
      th_ghwr: "Hold WR",
      th_tnat: "Train Prob%",
      th_gap: "G − T Gap",
      th_dadv: "MC dAdv",
      timeline_title: "EMA Greedy Pick% Evolution Across Snapshots (v13878 → Latest, tracking Step C/D)",
      s6_eye: "SECTION 06 · SYSTEMS & 6×4090D INFRASTRUCTURE",
      s6_title: "Systems Engineering: Scaling 6× RTX 4090D from 3,710 to 5,328 dec/s",
      s6_desc: "While enforcing strict deterministic full-GPU state/EMA/optimizer/RNG equality, we lifted 6-GPU throughput by +43.6%, cut update time from 36.3s to 18.6s, and eliminated 23% GPU idle bubbles.",
      s7_eye: "SECTION 07 · HONEST NEGATIVE RESULTS & OPEN FRONTIERS",
      s7_title: "Negative Results, Self-Corrections & Remaining Frontiers",
      s7_desc: "Real progress came just as much from falsifying hypotheses and catching subtle bugs—and those negative results point directly toward the architectural path beyond 90%.",
    },
  };

  function t(key) {
    return (I18N[STATE.lang] && I18N[STATE.lang][key]) || I18N.zh[key] || key;
  }

  function applyLang() {
    document.documentElement.lang = STATE.lang === "zh" ? "zh-CN" : "en";
    document.querySelectorAll("[data-i18n]").forEach((el) => {
      const k = el.getAttribute("data-i18n");
      if (t(k)) el.textContent = t(k);
    });
    document.querySelectorAll("[data-i18n-ph]").forEach((el) => {
      el.setAttribute("placeholder", t(el.getAttribute("data-i18n-ph")));
    });
    document.querySelectorAll(".lang-zh").forEach((el) => {
      el.style.display = STATE.lang === "zh" ? "" : "none";
    });
    document.querySelectorAll(".lang-en").forEach((el) => {
      el.style.display = STATE.lang === "en" ? "" : "none";
    });
    document.querySelectorAll(".lang-toggle button").forEach((btn) => {
      btn.classList.toggle("active", btn.getAttribute("data-lang") === STATE.lang);
    });
    hydrateKPIs();
    renderMainChart();
    renderMcNemar();
    renderCardTable();
    renderGreedyTimeline();
  }

  function hydrateKPIs() {
    const bm = D.bpmon1;
    const best = bm.best;
    const latest = bm.latest;
    const peakMc = bm.mcnemar.find((m) => m.v2 === best.v) || bm.mcnemar[bm.mcnemar.length - 1];
    document.getElementById("kpi-peak-val").textContent = `${best.wr.toFixed(2)}%`;
    document.getElementById("kpi-peak-sub").textContent =
      STATE.lang === "zh"
        ? `v${best.v} (${best.wins}/2,000) · 第三幕条件 ${best.a3_cond}% · 最新 v${latest.v} ${latest.wr}%`
        : `v${best.v} (${best.wins}/2,000) · Act 3 cond ${best.a3_cond}% · Latest v${latest.v} ${latest.wr}%`;

    if (peakMc) {
      document.getElementById("kpi-gain-val").textContent = `+${peakMc.diff_pp.toFixed(2)} pp`;
      document.getElementById("kpi-gain-sub").textContent =
        STATE.lang === "zh"
          ? `vs v10861 (${peakMc.wr1}% → ${peakMc.wr2}%) · z=${peakMc.z} · p<10⁻⁶`
          : `vs v10861 (${peakMc.wr1}% → ${peakMc.wr2}%) · z=${peakMc.z} · p<10⁻⁶`;
    }
    const decB = (bm.exported_decisions / 1e9).toFixed(2);
    document.getElementById("kpi-scale-val").textContent = `${decB}B`;
    document.getElementById("kpi-scale-sub").textContent =
      STATE.lang === "zh"
        ? `v${bm.exported_at_version} · 最高 5,328 dec/s (+43.6%) · ${bm.snapshots.length} 次全量评测`
        : `v${bm.exported_at_version} · up to 5,328 dec/s (+43.6%) · ${bm.snapshots.length} evals`;

    const btnPeak = document.getElementById("btn-snap-peak");
    const btnLatest = document.getElementById("btn-snap-latest");
    if (btnPeak && D.greedy.peak) btnPeak.textContent = `${t("snap_peak")} v${D.greedy.peak.v} (${D.greedy.peak.wr}%)`;
    if (btnLatest && D.greedy.latest) btnLatest.textContent = `${t("snap_latest")} v${D.greedy.latest.v} (${D.greedy.latest.wr}%)`;
  }

  function renderMainChart() {
    const stage = document.getElementById("main-chart-svg");
    const tip = document.getElementById("main-chart-tip");
    const snaps = D.bpmon1.snapshots;
    const tpts = D.training.points;
    const mode = STATE.chartMode;

    const W = 940, H = 370, pl = 56, pr = 26, pt = 34, pb = 42;
    const pw = W - pl - pr, ph = H - pt - pb;
    const minV = mode === "a3deaths" ? 9400 : 0;
    const maxV = Math.max(snaps[snaps.length - 1].v, tpts[tpts.length - 1].v, 16200);
    const sx = (v) => pl + ((v - minV) / Math.max(1, maxV - minV)) * pw;

    let yMin = 0, yMax = 100, yUnit = "%";
    if (mode === "a3deaths") { yMin = 0; yMax = 260; yUnit = ""; }
    else if (mode === "acts") { yMin = 70; yMax = 100; yUnit = "%"; }
    else if (mode === "ppo") { yMin = 0; yMax = 1.0; yUnit = ""; }
    const sy = (y) => pt + (1 - (y - yMin) / (yMax - yMin)) * ph;

    let parts = [];
    // Phase bands
    const bands = [
      [0, 9452, "#f4f6f8", "Baseline"],
      [9452, 10862, "#f8f4ed", "Seg A/B"],
      [10862, 15490, "#ebf5f5", "Step C"],
      [15490, maxV, "#fdf2eb", "Step D"],
    ];
    bands.forEach(([v0, v1, col, lbl]) => {
      if (v1 <= minV) return;
      const x0 = sx(Math.max(v0, minV)), x1 = sx(v1);
      parts.push(`<rect x="${x0.toFixed(1)}" y="${pt}" width="${Math.max(0, x1 - x0).toFixed(1)}" height="${ph}" fill="${col}"/>`);
      if (x1 - x0 > 42) {
        parts.push(`<text x="${((x0 + x1) / 2).toFixed(1)}" y="${pt + 15}" text-anchor="middle" font-size="11" font-weight="700" fill="#60727e">${lbl}</text>`);
      }
    });

    // Grid
    const yTicks = mode === "a3deaths" ? [0, 50, 100, 150, 200, 250]
      : mode === "acts" ? [70, 75, 80, 85, 90, 95, 100]
      : mode === "ppo" ? [0, 0.2, 0.4, 0.6, 0.8, 1.0]
      : [0, 20, 40, 60, 70, 80, 90, 100];
    yTicks.forEach((yv) => {
      const yy = sy(yv);
      parts.push(`<line x1="${pl}" y1="${yy.toFixed(1)}" x2="${W - pr}" y2="${yy.toFixed(1)}" stroke="${yv === 80 || yv === 90 ? "#bccbd2" : "#e3e9ec"}" stroke-width="1"/>`);
      parts.push(`<text x="${pl - 8}" y="${(yy + 4).toFixed(1)}" text-anchor="end" font-family="var(--mono)" font-size="10.5" fill="#60727e">${yv}${yUnit}</text>`);
    });

    // X ticks
    const stepX = mode === "a3deaths" ? 1000 : 2000;
    for (let xv = Math.ceil(minV / stepX) * stepX; xv <= maxV; xv += stepX) {
      const xx = sx(xv);
      parts.push(`<text x="${xx.toFixed(1)}" y="${pt + ph + 18}" text-anchor="middle" font-family="var(--mono)" font-size="10.5" fill="#60727e">v${(xv / 1000).toFixed(xv % 1000 ? 1 : 0)}k</text>`);
    }

    // Dividers
    [10862, 15490].forEach((dv) => {
      if (dv > minV) {
        const xx = sx(dv);
        parts.push(`<line x1="${xx.toFixed(1)}" y1="${pt}" x2="${xx.toFixed(1)}" y2="${pt + ph}" stroke="#b85035" stroke-dasharray="4,4" stroke-width="1.2" opacity="0.7"/>`);
      }
    });

    const filtered = snaps.filter((s) => s.v >= minV);
    const poly = (arr, xFn, yFn, stroke, width, dash = "") => {
      const pts = arr.map((p) => `${xFn(p).toFixed(1)},${yFn(p).toFixed(1)}`).join(" ");
      return `<polyline fill="none" stroke="${stroke}" stroke-width="${width}" ${dash ? `stroke-dasharray="${dash}"` : ""} points="${pts}"/>`;
    };

    let legendItems = [];
    if (mode === "winrate") {
      const trValid = tpts.filter((p) => p.run_win != null);
      parts.push(poly(trValid, (p) => sx(p.v), (p) => sy(p.run_win * 100), "#8ba7b0", 1.8));
      parts.push(poly(filtered.filter((s) => s.v >= 2500), (s) => sx(s.v), (s) => sy(s.a3_cond), "#c88a2b", 1.8, "5,3"));
      parts.push(poly(filtered, (s) => sx(s.v), (s) => sy(s.wr), "#1e6f78", 2.8));
      legendItems = [
        ["#1e6f78", STATE.lang === "zh" ? "BPMON1 EMA Greedy 胜率" : "BPMON1 EMA Greedy WR"],
        ["#c88a2b", STATE.lang === "zh" ? "第三幕条件通关率" : "Act 3 Cond. Clear"],
        ["#8ba7b0", STATE.lang === "zh" ? "在线采样训练胜率" : "Online Training WR"],
      ];
    } else if (mode === "a3deaths") {
      parts.push(poly(filtered, (s) => sx(s.v), (s) => sy(s.a3_b2), "#b85035", 2.6));
      parts.push(poly(filtered, (s) => sx(s.v), (s) => sy(s.a3_b1), "#1e6f78", 2.2));
      parts.push(poly(filtered, (s) => sx(s.v), (s) => sy(s.a1_e), "#c88a2b", 1.8, "4,3"));
      parts.push(poly(filtered, (s) => sx(s.v), (s) => sy(s.a1_b), "#697e8c", 1.6, "2,3"));
      legendItems = [
        ["#b85035", "Act 3 Boss 2"],
        ["#1e6f78", "Act 3 Boss 1"],
        ["#c88a2b", "Act 1 Elite"],
        ["#697e8c", "Act 1 Boss"],
      ];
    } else if (mode === "acts") {
      const f2 = filtered.filter((s) => s.v >= 4500);
      parts.push(poly(f2, (s) => sx(s.v), (s) => sy(s.a2_cond), "#226e45", 2.2));
      parts.push(poly(f2, (s) => sx(s.v), (s) => sy(s.a1_clear), "#1e6f78", 2.2));
      parts.push(poly(f2, (s) => sx(s.v), (s) => sy(s.a3_cond), "#b85035", 2.5));
      legendItems = [
        ["#226e45", STATE.lang === "zh" ? "Act 2 条件过关" : "Act 2 Cond."],
        ["#1e6f78", STATE.lang === "zh" ? "Act 1 过关率" : "Act 1 Clear"],
        ["#b85035", STATE.lang === "zh" ? "Act 3 条件通关" : "Act 3 Cond."],
      ];
    } else if (mode === "ppo") {
      const trV = tpts.filter((p) => p.p_ent != null && p.c_ent != null);
      parts.push(poly(trV, (p) => sx(p.v), (p) => sy(p.c_ev || 0), "#226e45", 1.7, "4,3"));
      parts.push(poly(trV, (p) => sx(p.v), (p) => sy(p.p_ev || 0), "#7d99a6", 1.7, "4,3"));
      parts.push(poly(trV, (p) => sx(p.v), (p) => sy(p.c_ent), "#1e6f78", 2.3));
      parts.push(poly(trV, (p) => sx(p.v), (p) => sy(p.p_ent), "#b85035", 2.3));
      legendItems = [
        ["#1e6f78", "C Entropy"],
        ["#b85035", "P Entropy"],
        ["#226e45", "C Value EV"],
        ["#7d99a6", "P Value EV"],
      ];
    }

    // Legend strip at top-left
    let lx = pl + 8;
    legendItems.forEach(([col, lbl]) => {
      parts.push(`<rect x="${lx}" y="8" width="11" height="11" rx="3" fill="${col}"/>`);
      parts.push(`<text x="${lx + 16}" y="18" font-size="11.5" font-weight="650" fill="#2c3f4d">${lbl}</text>`);
      lx += lbl.length * (STATE.lang === "zh" ? 11.5 : 7.2) + 34;
    });

    // Interactive hover points (for snapshot modes)
    if (mode !== "ppo") {
      filtered.forEach((s, idx) => {
        const cy = mode === "winrate" ? sy(s.wr) : mode === "a3deaths" ? sy(s.a3_b2) : sy(s.a3_cond);
        const isPeak = s.v === D.bpmon1.best.v;
        parts.push(`<circle class="pt-hover" data-idx="${idx}" cx="${sx(s.v).toFixed(1)}" cy="${cy.toFixed(1)}" r="${isPeak ? 5 : 3.2}" fill="${isPeak ? "#b85035" : "#1e6f78"}" stroke="#fff" stroke-width="1.1" style="cursor:pointer"/>`);
      });
    } else {
      tpts.forEach((p, idx) => {
        if (idx % 3 !== 0) return;
        parts.push(`<circle class="pt-ppo" data-idx="${idx}" cx="${sx(p.v).toFixed(1)}" cy="${sy(p.p_ent || 0).toFixed(1)}" r="4" fill="transparent" style="cursor:pointer"/>`);
      });
    }

    stage.innerHTML = `<svg viewBox="0 0 ${W} ${H}">${parts.join("")}</svg>`;

    const bindTip = (selector, fmt) => {
      stage.querySelectorAll(selector).forEach((el) => {
        el.addEventListener("mouseenter", (ev) => {
          const i = Number(el.getAttribute("data-idx"));
          tip.innerHTML = fmt(i);
          tip.classList.add("show");
          const rect = stage.getBoundingClientRect();
          const x = Math.min(rect.width - 280, Math.max(12, ev.clientX - rect.left + 12));
          const y = Math.max(10, ev.clientY - rect.top - 90);
          tip.style.left = `${x}px`;
          tip.style.top = `${y}px`;
        });
        el.addEventListener("mouseleave", () => tip.classList.remove("show"));
      });
    };

    if (mode !== "ppo") {
      bindTip(".pt-hover", (i) => {
        const s = filtered[i];
        const decS = s.dec ? `${(s.dec / 1e9).toFixed(2)}B decs` : "";
        return `<b>v${s.v} (e${s.ep})</b> ${decS}<br/>` +
          `BPMON1: <b>${s.wr.toFixed(2)}%</b> (${s.wins}/2000) · fl ${s.floor}<br/>` +
          `Act 1: ${s.a1_clear}% (E:${s.a1_e} B:${s.a1_b})<br/>` +
          `Act 2: ${s.a2_cond}% (E:${s.a2_e} B:${s.a2_b})<br/>` +
          `Act 3: ${s.a3_cond}% (B1:${s.a3_b1} B2:${s.a3_b2})`;
      });
    } else {
      bindTip(".pt-ppo", (i) => {
        const p = tpts[i];
        return `<b>v${p.v} (e${p.ep})</b><br/>` +
          `Train WR: ${(p.run_win * 100).toFixed(1)}% · Practice: ${(p.practice_win * 100).toFixed(1)}%<br/>` +
          `C ent: ${p.c_ent} · P ent: ${p.p_ent}<br/>` +
          `C EV: ${p.c_ev} · P EV: ${p.p_ev}<br/>` +
          `Deck: ${p.deck} · Potions: ${p.pot} · Smith/Heal: ${p.smith}/${p.heal}`;
      });
    }
  }

  function renderMcNemar() {
    const tbody = document.getElementById("mcnemar-body");
    if (!tbody) return;
    tbody.innerHTML = D.bpmon1.mcnemar.map((m) => {
      const cls = m.diff_pp >= 2.0 ? "pos" : m.diff_pp < 0 ? "neg" : "";
      const pStr = m.p < 0.0001 ? "< 0.0001" : m.p.toFixed(4);
      const sig = m.p < 0.01 ? `<span class="badge good">p ${pStr}</span>` : m.p < 0.05 ? `<span class="badge uncommon">p ${pStr}</span>` : `<span class="badge">p ${pStr}</span>`;
      return `<tr>
        <td><strong>${m.label}</strong></td>
        <td class="num">v${m.v1} (${m.wr1.toFixed(2)}%)</td>
        <td class="num">v${m.v2} (${m.wr2.toFixed(2)}%)</td>
        <td class="num ${cls}">${m.diff_pp >= 0 ? "+" : ""}${m.diff_pp.toFixed(2)} pp</td>
        <td class="num">+${m.gained} / -${m.lost}</td>
        <td class="num"><code>z=${m.z >= 0 ? "+" : ""}${m.z.toFixed(2)}</code> ${sig}</td>
      </tr>`;
    }).join("");
  }

  const WATCH_SET = new Set([
    "DARK_EMBRACE", "NOT_YET", "PACTS_END", "FORGOTTEN_RITUAL", "TRUE_GRIT", "DRUM_OF_BATTLE",
    "RUPTURE", "BARRICADE", "BREAKTHROUGH", "ONE_TWO_PUNCH", "ARMAMENTS", "BLOOD_WALL",
    "CINDER", "HELLRAISER", "INFERNO", "HEMOKINESIS", "HOWL_FROM_BEYOND", "WHIRLWIND"
  ]);

  function renderCardTable() {
    const src = STATE.cardSnap === "peak" ? (D.greedy.peak || D.greedy.latest) : (D.greedy.latest || D.greedy.peak);
    if (!src) return;
    const metaEl = document.getElementById("card-snap-meta");
    if (metaEl) {
      metaEl.textContent = STATE.lang === "zh"
        ? `当前查看：v${src.v} EMA Greedy（${src.wr}% · ${src.slates.toLocaleString()} 次选牌）对照同窗训练（${src.train_games.toLocaleString()} 局 · ${src.train_wr}%）`
        : `Viewing: v${src.v} EMA Greedy (${src.wr}% · ${src.slates.toLocaleString()} slates) vs matched training (${src.train_games.toLocaleString()} games · ${src.train_wr}%)`;
    }

    let rows = src.cards.map((c) => ({
      ...c,
      gap: c.t_nat != null ? +(c.g_pr - c.t_nat).toFixed(2) : 0,
      a1_a3: +(c.a1 - c.a3).toFixed(1),
    }));

    // Filter
    if (STATE.cardRarity !== "ALL") rows = rows.filter((r) => r.rarity === STATE.cardRarity);
    if (STATE.cardFilter === "core") rows = rows.filter((r) => r.g_pr >= 50);
    else if (STATE.cardFilter === "a1") rows = rows.filter((r) => r.a1 - r.a3 >= 20);
    else if (STATE.cardFilter === "scale") rows = rows.filter((r) => r.a3 - r.a1 >= 15);
    else if (STATE.cardFilter === "dilute") rows = rows.filter((r) => r.gap >= 6);
    else if (STATE.cardFilter === "phantom") rows = rows.filter((r) => r.gap <= -3);
    else if (STATE.cardFilter === "watch") rows = rows.filter((r) => WATCH_SET.has(r.key));

    const q = STATE.cardSearch.trim().toLowerCase();
    if (q) rows = rows.filter((r) => r.key.toLowerCase().includes(q) || (r.name || "").toLowerCase().includes(q));

    // Sort
    const { key, dir } = STATE.cardSort;
    rows.sort((a, b) => {
      const av = a[key] ?? -9999, bv = b[key] ?? -9999;
      if (typeof av === "string") return av.localeCompare(bv) * dir;
      return (av - bv) * dir;
    });

    const tbody = document.getElementById("cards-body");
    tbody.innerHTML = rows.map((r) => {
      const rCls = r.rarity === "Rare" ? "rare" : r.rarity === "Uncommon" ? "uncommon" : "common";
      const gapCls = r.gap >= 6 ? "pos" : r.gap <= -4 ? "neg" : "";
      const hwrCls = r.g_hwr != null && r.g_held >= 50 ? (r.g_hwr >= 89 ? "pos" : r.g_hwr < 81 ? "neg" : "") : "";
      const daStr = r.dadv != null ? `${r.dadv >= 0 ? "+" : ""}${r.dadv.toFixed(3)}` : "—";
      return `<tr>
        <td><strong>${r.key}</strong><br/><span style="font-size:11.5px;color:var(--muted)">${r.name}</span></td>
        <td><span class="badge ${rCls}">${r.rarity}</span></td>
        <td class="num">
          <div class="mini-bar-wrap">
            <div class="mini-track"><div class="mini-fill" style="width:${Math.min(100, r.g_pr)}%"></div></div>
            <strong>${r.g_pr.toFixed(1)}%</strong>
          </div>
          <div style="font-size:11px;color:var(--muted)">${r.g_pk}/${r.g_off}</div>
        </td>
        <td class="num" style="font-family:var(--mono);font-size:12px">${r.a1.toFixed(0)} / ${r.a2.toFixed(0)} / ${r.a3.toFixed(0)}%</td>
        <td class="num">${r.g_hr.toFixed(1)}%</td>
        <td class="num ${hwrCls}">${r.g_hwr != null ? `${r.g_hwr.toFixed(1)}%` : "—"} <span style="font-size:11px;color:var(--muted)">(${r.g_held})</span></td>
        <td class="num">${r.t_nat != null ? `${r.t_nat.toFixed(1)}%` : "—"}</td>
        <td class="num ${gapCls}">${r.gap >= 0 ? "+" : ""}${r.gap.toFixed(1)} pp</td>
        <td class="num" style="font-family:var(--mono);font-size:12px">${daStr}</td>
      </tr>`;
    }).join("");
    document.getElementById("cards-count").textContent = `${rows.length} / ${src.cards.length}`;
  }

  function renderGreedyTimeline() {
    const el = document.getElementById("greedy-timeline-table");
    if (!el || !D.greedy.timeline || !D.greedy.timeline.length) return;
    const tl = D.greedy.timeline;
    const track = ["BARRICADE", "FEEL_NO_PAIN", "BURNING_PACT", "TRUE_GRIT", "DRUM_OF_BATTLE", "NOT_YET", "FORGOTTEN_RITUAL", "PACTS_END", "DARK_EMBRACE"];
    const head = `<tr><th>${t("th_card")}</th>` + tl.map((x) => `<th class="num">v${x.v}<br/><span style="font-weight:500;color:var(--muted);font-size:11px">${x.wr}%</span></th>`).join("") + `</tr>`;
    const body = track.map((ck) => {
      const cells = tl.map((x) => {
        const c = x.cards[ck];
        const v = c ? c.pr : 0;
        const hi = v >= 10 ? "teal-txt" : v === 0 ? "neg" : "";
        return `<td class="num ${hi}">${v.toFixed(1)}%</td>`;
      }).join("");
      return `<tr><td><code>${ck}</code></td>${cells}</tr>`;
    }).join("");
    el.innerHTML = `<thead>${head}</thead><tbody>${body}</tbody>`;
  }

  // Wire up controls
  document.querySelectorAll(".lang-toggle button").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.lang = btn.getAttribute("data-lang");
      localStorage.setItem("bipolicy_lang", STATE.lang);
      applyLang();
    });
  });

  document.querySelectorAll("#chart-tabs .tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.chartMode = btn.getAttribute("data-mode");
      document.querySelectorAll("#chart-tabs .tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
      renderMainChart();
    });
  });

  document.querySelectorAll("#snap-tabs .tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.cardSnap = btn.getAttribute("data-snap");
      document.querySelectorAll("#snap-tabs .tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
      renderCardTable();
    });
  });

  document.querySelectorAll("#card-filter-tabs .tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.cardFilter = btn.getAttribute("data-filter");
      document.querySelectorAll("#card-filter-tabs .tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
      renderCardTable();
    });
  });

  const raritySel = document.getElementById("rarity-select");
  if (raritySel) raritySel.addEventListener("change", () => { STATE.cardRarity = raritySel.value; renderCardTable(); });

  const searchInp = document.getElementById("card-search");
  if (searchInp) searchInp.addEventListener("input", () => { STATE.cardSearch = searchInp.value; renderCardTable(); });

  document.querySelectorAll("#cards-table th.sortable").forEach((th) => {
    th.addEventListener("click", () => {
      const k = th.getAttribute("data-sort");
      if (STATE.cardSort.key === k) STATE.cardSort.dir *= -1;
      else STATE.cardSort = { key: k, dir: k === "key" ? 1 : -1 };
      renderCardTable();
    });
  });

  applyLang();
})();
