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
      nav_results: "胜率曲线",
      nav_cards: "AI 选牌库",
      nav_anatomy: "败局解剖",
      nav_arch: "双脑设计",
      nav_recipe: "破局五招",
      nav_infra: "训练提速",
      nav_limits: "反思与展望",
      nav_monitor: "完整监控",
      eyebrow: "SLAY THE SPIRE 2 · IRONCLAD ASCENSION 10 · ZERO-SEARCH TWO-BRAIN AI",
      hero_title: "BiPolicy-StS2：不靠“读档”与“穷举搜索”，双脑 AI 挑战铁甲进阶 10",
      hero_sub: "完全不看牌堆顺序、不做未来推演，只凭神经网络直觉出牌。我们将《杀戮尖塔 2》拆成“战斗大脑”和“构筑大脑”两个独立 AI，在 2,000 局固定随机种子的严苛测试中，从 80% 瓶颈突破至 87.00% 胜率，进入第三幕面对双 Boss 时的通关率达到 93.6%。",
      btn_cards: "探索 87% 胜率 AI 的选牌库",
      btn_recipe: "它是怎么突破 80% 瓶颈的？",
      btn_monitor: "完整训练主监控",
      btn_weights: "下载 87% 峰值模型",
      btn_data: "原始评测数据 JSON",
      kpi1_lbl: "2,000 局固定种子最高胜率",
      kpi2_lbl: "打破 80% 瓶颈后的净提升",
      kpi3_lbl: "纯自博弈训练规模",
      kpi4_lbl: "实战出牌方式（零搜索）",
      kpi4_val: "双脑直觉",
      kpi4_sub: "战斗脑 + 构筑脑各司其职，单次前向毫秒级出牌",
      s1_eye: "SECTION 01 · WIN-RATE JOURNEY",
      s1_title: "从 0% 到 87%：2,000 局固定种子的成长轨迹",
      s1_desc: "为了杜绝“挑好种子秀操作”，我们在训练全程固定使用同一批 2,000 个随机种子，先后做了 73 次全量无搜索测试。悬停曲线任意节点，即可查看每一幕的详细过关率与阵亡分布。",
      tab_wr: "总胜率成长曲线",
      tab_a3: "第三幕双 Boss 阵亡腰斩",
      tab_acts: "三幕各自通关率",
      tab_ppo: "训练探索度与预测准度",
      mcnemar_title: "关键阶段对比（完全相同的 2,000 个随机种子逐局对照）",
      th_milestone: "成长阶段对比",
      th_before: "改造前",
      th_after: "改造后",
      th_diff: "胜率提升",
      th_flips: "逐局翻转 (+多赢/-多输)",
      th_zp: "统计显著性",
      s2_eye: "SECTION 04 · TWO-BRAIN ARCHITECTURE",
      s2_title: "为什么拆成“战斗大脑”和“构筑大脑”两个独立 AI？",
      s2_desc: "打一场战斗要走几十步，追求算清每一点伤害与格挡；而选牌、走地图、逛商店一整局只有四五十步，决定的是 30 层之后能不能打过双 Boss。把这两种截然不同的思考拆给两个独立神经网络，训练起来互不干扰。",
      s3_eye: "SECTION 03 · DETECTIVE WORK BEFORE TUNING",
      s3_title: "为什么一度卡在 80%？2,576 次“残局重打”揭开真相",
      s3_desc: "当 AI 的胜率长期停在 80% 上不去时，我们没有盲目调参，而是把几百场败局原封不动回放出来，再在战前存档点换随机发牌重打 8 遍（共 2,576 场），把“发牌员判死刑”和“AI 自己失误”彻底拆开。",
      s4_eye: "SECTION 05 · FIVE IDEAS THAT BROKE THE 80% CEILING",
      s4_title: "从 80% 冲到 87%：真正奏效的五招训练方法",
      s4_desc: "所有改动都直接来自前面的败局解剖，并整理成了可直接复现的配置文件与单元测试。",
      s5_eye: "SECTION 02 · INSIDE AN 87% IRONCLAD BRAIN",
      s5_title: "87% 胜率的 AI 到底爱拿什么牌？80 张铁甲卡牌全透视",
      s5_desc: "我们在 2,000 局实战测试中记录了超过 25,000 次选牌界面，完整统计了 AI 对全部 80 张铁甲战士卡牌的真实偏好：一幕怎么抢节奏、二三幕怎么转后期引擎、拿到哪些牌胜率最高，都可以直接搜索和排序。",
      snap_peak: "历史峰值版",
      snap_latest: "最新稳态版",
      f_all: "全部 80 卡",
      f_core: "核心必拿 (≥50%)",
      f_a1: "一幕抢节奏 (前高后低)",
      f_scale: "二三幕引擎 (前低后高)",
      f_dilute: "实战远比训练更爱拿",
      f_phantom: "训练虚高 · 实战不拿",
      f_watch: "消耗流与重点观察卡",
      search_ph: "搜索卡牌英文名或关键词...",
      th_card: "卡牌",
      th_rar: "稀有度",
      th_gpick: "实战抓取率",
      th_acts: "1 / 2 / 3 幕%",
      th_ghold: "成局持有率",
      th_ghwr: "持有局胜率",
      th_tnat: "训练时选率",
      th_gap: "实战 − 训练",
      th_dadv: "边际胜率贡献",
      timeline_title: "消耗流与关键单卡的实战抓取率演变（最近 9 次全量评测）",
      s6_eye: "SECTION 06 · 6× RTX 4090D SPEED ENGINEERING",
      s6_title: "六卡算力压榨：把训练速度从 3,710 拉到 5,328 次决策/秒",
      s6_desc: "没有超算集群，只用一台 6× RTX 4090D 机器跑完 21.2 亿次决策。我们在严格保证训练数学逐位等价的前提下，把有效吞吐提升了 +43.6%。",
      s7_eye: "SECTION 07 · HONEST LESSONS & THE ROAD TO 90%+",
      s7_title: "坦诚复盘：走不通的弯路，以及冲向 90%+ 的最后两道墙",
      s7_desc: "同样坦诚地记录被实证推翻的直觉和尚未攻克的上限，让后来者少走弯路。",
    },
    en: {
      nav_results: "Win Curve",
      nav_cards: "Card Brain",
      nav_anatomy: "Loss Anatomy",
      nav_arch: "Two Brains",
      nav_recipe: "5 Key Ideas",
      nav_infra: "Speedup",
      nav_limits: "Lessons",
      nav_monitor: "Full Monitor",
      eyebrow: "SLAY THE SPIRE 2 · IRONCLAD ASCENSION 10 · ZERO-SEARCH TWO-BRAIN AI",
      hero_title: "BiPolicy-StS2: Two-Brain AI Reaching 87% on Ironclad A10 Without Tree Search",
      hero_sub: "No save-scumming, no peeking at draw order, and zero lookahead search. By splitting Slay the Spire 2 into a Combat Brain and a Deckbuilding Brain, our pure neural AI broke through an 80% plateau to hit an 87.00% peak across 2,000 fixed seeds—clearing Act 3's double boss 93.6% of the time.",
      btn_cards: "Explore the 87% AI's Card Picks",
      btn_recipe: "How We Broke the 80% Ceiling",
      btn_monitor: "Full Training Monitor",
      btn_weights: "Download 87% Model",
      btn_data: "Raw Benchmark JSON",
      kpi1_lbl: "Peak Win Rate (2,000 Fixed Seeds)",
      kpi2_lbl: "Net Gain Past the 80% Ceiling",
      kpi3_lbl: "Pure Self-Play Training Scale",
      kpi4_lbl: "Direct Play (Zero Search)",
      kpi4_val: "Two Brains",
      kpi4_sub: "Separate Combat & Deckbuilding networks, millisecond decisions",
      s1_eye: "SECTION 01 · WIN-RATE JOURNEY",
      s1_title: "From 0% to 87%: Full 2,000-Seed Benchmark Trajectory",
      s1_desc: "To keep evaluation 100% fair, we tested on the exact same 2,000 fixed seeds 73 times with zero lookahead search. Hover any point on the curve for per-act survival and death counts.",
      tab_wr: "Overall Win Rate",
      tab_a3: "Act 3 Double-Boss Drop",
      tab_acts: "Per-Act Survival",
      tab_ppo: "Exploration & Value Fit",
      mcnemar_title: "Head-to-Head Milestone Comparisons (Same 2,000 Seeds)",
      th_milestone: "Milestone Comparison",
      th_before: "Before",
      th_after: "After",
      th_diff: "Net Gain",
      th_flips: "Seed Flips (+Won/-Lost)",
      th_zp: "Significance",
      s2_eye: "SECTION 04 · TWO-BRAIN ARCHITECTURE",
      s2_title: "Why Split Combat and Deckbuilding Into Two Separate AI Brains?",
      s2_desc: "A single fight takes dozens of tactical turns calculating exact lethal and block, while drafting, pathing, and shopping happen ~50 times a run to shape your deck 30 floors later. Separating them lets each brain specialize without interfering with the other.",
      s3_eye: "SECTION 03 · DETECTIVE WORK BEFORE TUNING",
      s3_title: "Why Was It Stuck at 80%? 2,576 Fight Replays Revealed the Truth",
      s3_desc: "When win rate flatlined around 80%, we stopped guessing and replayed hundreds of lost runs verbatim—then rerolled each lost fight 8 times with fresh draw RNG (2,576 replays total) to separate truly unwinnable decks from fixable mistakes.",
      s4_eye: "SECTION 05 · FIVE IDEAS THAT BROKE THE 80% CEILING",
      s4_title: "From 80% to 87%: Five Training Changes That Actually Worked",
      s4_desc: "Every change came directly from the replay findings above and is archived with reproducible configs and unit tests.",
      s5_eye: "SECTION 02 · INSIDE AN 87% IRONCLAD BRAIN",
      s5_title: "What Cards Does an 87% Ironclad AI Actually Love? All 80 Cards",
      s5_desc: "Across 25,000+ card reward screens in 2,000 live benchmark runs, we logged every single pick and skip—search and sort all 80 Ironclad cards to see Act 1 tempo picks, Act 2–3 scaling engines, and win rates.",
      snap_peak: "Peak Model",
      snap_latest: "Latest Model",
      f_all: "All 80 Cards",
      f_core: "Must-Picks (≥50%)",
      f_a1: "Act 1 Tempo (Early ≫ Late)",
      f_scale: "Late Engines (Late ≫ Early)",
      f_dilute: "Picked More Live Than in Train",
      f_phantom: "Training Mirage (Skipped Live)",
      f_watch: "Exhaust & Tracked Cards",
      search_ph: "Search card name...",
      th_card: "Card",
      th_rar: "Rarity",
      th_gpick: "Live Pick%",
      th_acts: "Act 1 / 2 / 3%",
      th_ghold: "In Deck%",
      th_ghwr: "Win Rate w/ Card",
      th_tnat: "Train Pick%",
      th_gap: "Live − Train",
      th_dadv: "Marginal Value",
      timeline_title: "How Live Pick Rates Shifted Across the Last 9 Full Benchmarks",
      s6_eye: "SECTION 06 · 6× RTX 4090D SPEED ENGINEERING",
      s6_title: "6× RTX 4090D Engineering: 3,710 → 5,328 Decisions/Sec (+43.6%)",
      s6_desc: "No supercomputer cluster—just one 6× RTX 4090D box running 2.12 billion decisions. Every speedup was verified for bit-for-bit mathematical equivalence.",
      s7_eye: "SECTION 07 · HONEST LESSONS & THE ROAD TO 90%+",
      s7_title: "Honest Lessons: Detours That Failed & Two Levers Toward 90%+",
      s7_desc: "We also document what did not work and the exact remaining bottlenecks so others building StS2 AI can skip our dead ends.",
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
        ? `${best.wins.toLocaleString()} 胜 / 2,000 局 · 进第三幕后通关率 ${best.a3_cond}% · 最新稳态 ${latest.wr}%`
        : `${best.wins.toLocaleString()}/2,000 wins · ${best.a3_cond}% Act 3 survival · Latest ${latest.wr}%`;

    if (peakMc) {
      const netWins = peakMc.gained - peakMc.lost;
      document.getElementById("kpi-gain-val").textContent = `+${peakMc.diff_pp.toFixed(2)}%`;
      document.getElementById("kpi-gain-sub").textContent =
        STATE.lang === "zh"
          ? `同 2,000 局净多赢 ${netWins} 局（${peakMc.wr1}% → ${peakMc.wr2}%）· 绝非运气`
          : `+${netWins} net wins on same 2,000 seeds (${peakMc.wr1}% → ${peakMc.wr2}%)`;
    }
    const decB = (bm.exported_decisions / 1e9).toFixed(2);
    document.getElementById("kpi-scale-val").textContent = `${decB}B`;
    document.getElementById("kpi-scale-sub").textContent =
      STATE.lang === "zh"
        ? `6× 4090D 最高 5,328 次决策/秒 (+43.6%) · ${bm.snapshots.length} 次全量测试`
        : `6× 4090D up to 5,328 dec/s (+43.6%) · ${bm.snapshots.length} full tests`;

    const btnPeak = document.getElementById("btn-snap-peak");
    const btnLatest = document.getElementById("btn-snap-latest");
    if (btnPeak && D.greedy.peak) btnPeak.textContent = `${t("snap_peak")} (${D.greedy.peak.wr}%)`;
    if (btnLatest && D.greedy.latest) btnLatest.textContent = `${t("snap_latest")} (${D.greedy.latest.wr}%)`;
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
    const zh = STATE.lang === "zh";
    const bands = [
      [0, 9452, "#f4f6f8", zh ? "阶段 1 · 基础双脑" : "Phase 1 · Baseline"],
      [9452, 10862, "#f8f4ed", zh ? "80% 瓶颈" : "80% Plateau"],
      [10862, 15490, "#ebf5f5", zh ? "阶段 2 · 破局改造" : "Phase 2 · Breakthrough"],
      [15490, maxV, "#fdf2eb", zh ? "阶段 3" : "Phase 3"],
    ];
    bands.forEach(([v0, v1, col, lbl]) => {
      if (v1 <= minV) return;
      const x0 = sx(Math.max(v0, minV)), x1 = sx(v1);
      parts.push(`<rect x="${x0.toFixed(1)}" y="${pt}" width="${Math.max(0, x1 - x0).toFixed(1)}" height="${ph}" fill="${col}"/>`);
      if (x1 - x0 > 46) {
        parts.push(`<text x="${((x0 + x1) / 2).toFixed(1)}" y="${pt + 15}" text-anchor="middle" font-size="11" font-weight="700" fill="#60727e">${lbl}</text>`);
      }
    });

    const yTicks = mode === "a3deaths" ? [0, 50, 100, 150, 200, 250]
      : mode === "acts" ? [70, 75, 80, 85, 90, 95, 100]
      : mode === "ppo" ? [0, 0.2, 0.4, 0.6, 0.8, 1.0]
      : [0, 20, 40, 60, 70, 80, 90, 100];
    yTicks.forEach((yv) => {
      const yy = sy(yv);
      parts.push(`<line x1="${pl}" y1="${yy.toFixed(1)}" x2="${W - pr}" y2="${yy.toFixed(1)}" stroke="${yv === 80 || yv === 90 ? "#bccbd2" : "#e3e9ec"}" stroke-width="1"/>`);
      parts.push(`<text x="${pl - 8}" y="${(yy + 4).toFixed(1)}" text-anchor="end" font-family="var(--mono)" font-size="10.5" fill="#60727e">${yv}${yUnit}</text>`);
    });

    const totalDecB = D.bpmon1.exported_decisions / 1e9;
    const stepX = mode === "a3deaths" ? 1000 : 2000;
    for (let xv = Math.ceil(minV / stepX) * stepX; xv <= maxV; xv += stepX) {
      const xx = sx(xv);
      const decLbl = xv === 0 ? "0" : `${((xv / maxV) * totalDecB).toFixed(1)}B`;
      parts.push(`<text x="${xx.toFixed(1)}" y="${pt + ph + 18}" text-anchor="middle" font-family="var(--mono)" font-size="10.5" fill="#60727e">${decLbl}</text>`);
    }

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
        ["#1e6f78", zh ? "2,000 局实战胜率（零搜索）" : "2,000-Seed Live Win Rate"],
        ["#c88a2b", zh ? "进第三幕后通关率" : "Act 3 Survival (given entry)"],
        ["#8ba7b0", zh ? "训练期胜率（含探索噪声）" : "Training Win Rate (w/ explore)"],
      ];
    } else if (mode === "a3deaths") {
      parts.push(poly(filtered, (s) => sx(s.v), (s) => sy(s.a3_b2), "#b85035", 2.6));
      parts.push(poly(filtered, (s) => sx(s.v), (s) => sy(s.a3_b1), "#1e6f78", 2.2));
      parts.push(poly(filtered, (s) => sx(s.v), (s) => sy(s.a1_e), "#c88a2b", 1.8, "4,3"));
      parts.push(poly(filtered, (s) => sx(s.v), (s) => sy(s.a1_b), "#697e8c", 1.6, "2,3"));
      legendItems = [
        ["#b85035", zh ? "第三幕 Boss 2 阵亡数" : "Act 3 Boss 2 Deaths"],
        ["#1e6f78", zh ? "第三幕 Boss 1 阵亡数" : "Act 3 Boss 1 Deaths"],
        ["#c88a2b", zh ? "第一幕精英阵亡数" : "Act 1 Elite Deaths"],
        ["#697e8c", zh ? "第一幕 Boss 阵亡数" : "Act 1 Boss Deaths"],
      ];
    } else if (mode === "acts") {
      const f2 = filtered.filter((s) => s.v >= 4500);
      parts.push(poly(f2, (s) => sx(s.v), (s) => sy(s.a2_cond), "#226e45", 2.2));
      parts.push(poly(f2, (s) => sx(s.v), (s) => sy(s.a1_clear), "#1e6f78", 2.2));
      parts.push(poly(f2, (s) => sx(s.v), (s) => sy(s.a3_cond), "#b85035", 2.5));
      legendItems = [
        ["#226e45", zh ? "进第二幕后通关率" : "Act 2 Survival"],
        ["#1e6f78", zh ? "第一幕通关率" : "Act 1 Clear"],
        ["#b85035", zh ? "进第三幕后通关率" : "Act 3 Survival"],
      ];
    } else if (mode === "ppo") {
      const trV = tpts.filter((p) => p.p_ent != null && p.c_ent != null);
      parts.push(poly(trV, (p) => sx(p.v), (p) => sy(p.c_ev || 0), "#226e45", 1.7, "4,3"));
      parts.push(poly(trV, (p) => sx(p.v), (p) => sy(p.p_ev || 0), "#7d99a6", 1.7, "4,3"));
      parts.push(poly(trV, (p) => sx(p.v), (p) => sy(p.c_ent), "#1e6f78", 2.3));
      parts.push(poly(trV, (p) => sx(p.v), (p) => sy(p.p_ent), "#b85035", 2.3));
      legendItems = [
        ["#1e6f78", zh ? "战斗脑探索度" : "Combat Entropy"],
        ["#b85035", zh ? "构筑脑探索度" : "Deckbrain Entropy"],
        ["#226e45", zh ? "战斗胜率预测准度" : "Combat Value Fit"],
        ["#7d99a6", zh ? "构筑胜率预测准度" : "Deckbrain Value Fit"],
      ];
    }

    let lx = pl + 8;
    legendItems.forEach(([col, lbl]) => {
      parts.push(`<rect x="${lx}" y="8" width="11" height="11" rx="3" fill="${col}"/>`);
      parts.push(`<text x="${lx + 16}" y="18" font-size="11.5" font-weight="650" fill="#2c3f4d">${lbl}</text>`);
      lx += lbl.length * (zh ? 11.5 : 7.0) + 34;
    });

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
        const decS = s.dec ? `${(s.dec / 1e9).toFixed(2)}B` : "";
        return zh
          ? `<b>总胜率 ${s.wr.toFixed(2)}%</b>（${s.wins}/2,000）· 均层 ${s.floor}<br/>` +
            `第一幕过关：${s.a1_clear}%（精英死 ${s.a1_e} · Boss 死 ${s.a1_b}）<br/>` +
            `第二幕存活：${s.a2_cond}%（精英死 ${s.a2_e} · Boss 死 ${s.a2_b}）<br/>` +
            `第三幕存活：${s.a3_cond}%（Boss1 死 ${s.a3_b1} · Boss2 死 ${s.a3_b2}）<br/>` +
            `<span style="opacity:0.75">快照 #${s.v} ${decS}</span>`
          : `<b>Win Rate ${s.wr.toFixed(2)}%</b> (${s.wins}/2,000) · Avg floor ${s.floor}<br/>` +
            `Act 1 Clear: ${s.a1_clear}% (Elite:${s.a1_e} Boss:${s.a1_b})<br/>` +
            `Act 2 Survival: ${s.a2_cond}% (Elite:${s.a2_e} Boss:${s.a2_b})<br/>` +
            `Act 3 Survival: ${s.a3_cond}% (B1:${s.a3_b1} B2:${s.a3_b2})<br/>` +
            `<span style="opacity:0.75">Checkpoint #${s.v} ${decS}</span>`;
      });
    } else {
      bindTip(".pt-ppo", (i) => {
        const p = tpts[i];
        return zh
          ? `<b>训练胜率 ${(p.run_win * 100).toFixed(1)}%</b> · 专项练习 ${(p.practice_win * 100).toFixed(1)}%<br/>` +
            `战斗探索度：${p.c_ent} · 构筑探索度：${p.p_ent}<br/>` +
            `平均牌组：${p.deck} 张 · 喝药：${p.pot} · 锻造/休息：${p.smith}/${p.heal}`
          : `<b>Train WR ${(p.run_win * 100).toFixed(1)}%</b> · Practice ${(p.practice_win * 100).toFixed(1)}%<br/>` +
            `Combat Ent: ${p.c_ent} · Deck Ent: ${p.p_ent}<br/>` +
            `Avg Deck: ${p.deck} · Potions: ${p.pot} · Smith/Rest: ${p.smith}/${p.heal}`;
      });
    }
  }

  function friendlyMilestone(m) {
    const zh = STATE.lang === "zh";
    const mapZh = {
      "9732-10861": "80% 瓶颈期继续盲训（几乎没涨）",
      "10011-10861": "改造前最后几亿步（完全停滞）",
      "10861-11970": "破局改造初期：首次冲破 82%",
      "10861-12809": "破局改造 16 小时：站稳 83.5%",
      "10861-13614": "破局改造中期：击穿 85% 大关",
      "10861-14411": "历史最高峰值：冲上 87.00%！",
      "10861-15867": "瓶颈期 → 最新稳态版（85.85%）",
      "15488-15867": "后期消耗流包微调阶段",
    };
    const mapEn = {
      "9732-10861": "80% Plateau (extra training alone)",
      "10011-10861": "Pre-Breakthrough Flatline",
      "10861-11970": "Early Breakthrough: Past 82%",
      "10861-12809": "16 Hours In: Past 83.5%",
      "10861-13614": "Mid Breakthrough: Breaking 85%",
      "10861-14411": "All-Time Peak: 87.00%!",
      "10861-15867": "Plateau → Latest Steady (85.85%)",
      "15488-15867": "Late Exhaust-Pack Fine-Tuning",
    };
    const k = `${m.v1}-${m.v2}`;
    return (zh ? mapZh[k] : mapEn[k]) || m.label;
  }

  function renderMcNemar() {
    const tbody = document.getElementById("mcnemar-body");
    if (!tbody) return;
    const zh = STATE.lang === "zh";
    tbody.innerHTML = D.bpmon1.mcnemar.map((m) => {
      const cls = m.diff_pp >= 2.0 ? "pos" : m.diff_pp < 0 ? "neg" : "";
      const pStr = m.p < 0.0001 ? "< 0.0001" : m.p.toFixed(4);
      const badgeTxt = m.p < 0.001
        ? (zh ? `极显著 (p ${pStr})` : `Very strong (p ${pStr})`)
        : m.p < 0.05
        ? (zh ? `显著 (p ${pStr})` : `Significant (p ${pStr})`)
        : (zh ? `无显著差异` : `Noise (p ${pStr})`);
      const sig = m.p < 0.01 ? `<span class="badge good">${badgeTxt}</span>` : m.p < 0.05 ? `<span class="badge uncommon">${badgeTxt}</span>` : `<span class="badge">${badgeTxt}</span>`;
      return `<tr>
        <td><strong>${friendlyMilestone(m)}</strong></td>
        <td class="num">${m.wr1.toFixed(2)}%</td>
        <td class="num">${m.wr2.toFixed(2)}%</td>
        <td class="num ${cls}">${m.diff_pp >= 0 ? "+" : ""}${m.diff_pp.toFixed(2)}%</td>
        <td class="num">+${m.gained} / -${m.lost}</td>
        <td class="num">${sig}</td>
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
        ? `当前查看：${STATE.cardSnap === "peak" ? "历史峰值版" : "最新稳态版"}（2,000 局实战胜率 ${src.wr}% · 统计 ${src.slates.toLocaleString()} 次选牌界面），对照同期训练对局（${src.train_games.toLocaleString()} 局）`
        : `Viewing: ${STATE.cardSnap === "peak" ? "Peak Model" : "Latest Model"} (${src.wr}% across ${src.slates.toLocaleString()} live draft screens) vs. ${src.train_games.toLocaleString()} training runs`;
    }

    let rows = src.cards.map((c) => ({
      ...c,
      gap: c.t_nat != null ? +(c.g_pr - c.t_nat).toFixed(2) : 0,
      a1_a3: +(c.a1 - c.a3).toFixed(1),
    }));

    if (STATE.cardRarity !== "ALL") rows = rows.filter((r) => r.rarity === STATE.cardRarity);
    if (STATE.cardFilter === "core") rows = rows.filter((r) => r.g_pr >= 50);
    else if (STATE.cardFilter === "a1") rows = rows.filter((r) => r.a1 - r.a3 >= 20);
    else if (STATE.cardFilter === "scale") rows = rows.filter((r) => r.a3 - r.a1 >= 15);
    else if (STATE.cardFilter === "dilute") rows = rows.filter((r) => r.gap >= 6);
    else if (STATE.cardFilter === "phantom") rows = rows.filter((r) => r.gap <= -3);
    else if (STATE.cardFilter === "watch") rows = rows.filter((r) => WATCH_SET.has(r.key));

    const q = STATE.cardSearch.trim().toLowerCase();
    if (q) rows = rows.filter((r) => r.key.toLowerCase().includes(q) || (r.name || "").toLowerCase().includes(q));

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
        <td class="num ${gapCls}">${r.gap >= 0 ? "+" : ""}${r.gap.toFixed(1)}%</td>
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
    const head = `<tr><th>${t("th_card")}</th>` + tl.map((x, idx) => `<th class="num">#${idx + 1}<br/><span style="font-weight:500;color:var(--muted);font-size:11px">${x.wr}%</span></th>`).join("") + `</tr>`;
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
