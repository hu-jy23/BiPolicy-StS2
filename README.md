<div align="center">

# BiPolicy-StS2

### 解耦式双策略强化学习：杀戮尖塔 2 铁甲战士进阶 10 通关研究

**Decoupled Combat & Planning RL for *Slay the Spire 2* (Ironclad Ascension 10)**

[![Peak BPMON1](https://img.shields.io/badge/BPMON1%20Peak-87.00%25%20(1740%2F2000)-0f766e?style=for-the-badge)](https://hu-jy23.github.io/BiPolicy-StS2/)
[![Step C/D Gain](https://img.shields.io/badge/Step%20C%2FD%20McNemar-%2B6.85%20pp%20(z%3D6.69)-1d4ed8?style=for-the-badge)](./docs/reports/03_step_a_to_d_recipe.md)
[![Throughput](https://img.shields.io/badge/6%C3%974090D%20Throughput-5%2C328%20dec%2Fs-7c3aed?style=for-the-badge)](./diagnostics/STEPD_INFRA_REPAIR.md)
[![Scale](https://img.shields.io/badge/Scale-2.12B%20Decisions-334155?style=for-the-badge)](./docs/data/training_curve.json)
[![License: MIT](https://img.shields.io/badge/License-MIT-475569?style=for-the-badge)](./LICENSE)

**[在线交互式项目网页 / Live Project Page (中文 / EN)](https://hu-jy23.github.io/BiPolicy-StS2/)** ·
**[架构与观测报告](./docs/reports/01_architecture_and_obs.md)** ·
**[败局与反事实解剖](./docs/reports/02_failure_anatomy.md)** ·
**[Step A–D 训练配方](./docs/reports/03_step_a_to_d_recipe.md)** ·
**[致谢与来源](./ACKNOWLEDGMENTS.md)**

</div>

---

## 核心成果一览（Executive Summary）

**BiPolicy-StS2** 探索了一条与单策略巨型网络不同的强化学习路线：将《杀戮尖塔 2》（*Slay the Spire 2*，Ironclad Ascension 10）的完整决策过程显式解耦为两个异步训练、各自专精的策略网络——**战斗策略 $C$（Combat）** 与 **规划策略 $P$（Planning）**——在完全**零人类轨迹、零对手搜索、单步无树前向**的纯自博弈（Pure Model-Free Self-Play RL）范式下，仅凭 **6× RTX 4090D** 算力跑过 **21.2 亿（2.12B）次决策**，在 2,000 个固定测试种子（`BPMON1`，EMA Greedy 确定性评测）上将胜率从平台期 **80.15%** 推升至历史峰值 **87.00%（1,740 / 2,000）**，配对 McNemar 检验达到 **$+6.85\text{ pp}\ (z=+6.69,\ p<10^{-10})$**。

| 核心维度 | 指标数值 | 统计说明与来源 |
| :--- | :--- | :--- |
| **历史峰值胜率（Peak BPMON1）** | **87.00%（1,740 / 2,000）** | `v14411`，固定 2,000 种子，EMA Greedy 无搜索评测 |
| **最新稳态胜率（Latest Step D）** | **85.85%（1,717 / 2,000）** | `v15867`；近 7 次快照稳定在 **85.5%–86.0%** 区间 |
| **Step C/D 配对净增益** | **+6.85 pp 峰值 / +5.70 pp 稳态** | 对照 `v10861`（80.15%），McNemar `z=+6.69 / +5.46` |
| **第三幕双 Boss 条件通关率** | **93.60%**（`v14411`） | 第三幕 Boss 1 死亡 `44 → 16`，Boss 2 死亡 `191 → 93` |
| **第一幕通关率（Latest）** | **95.70%**（`v15867`） | 第一幕精英死亡降至 `27 / 2,000`（9 层前早精英仅 `9`） |
| **第二幕条件通关率** | **97.69%**（`v14411`） | `v15867` 为 `97.60%` |
| **总训练决策量与吞吐** | **2.116B 决策 · 5,328 dec/s** | 6× RTX 4090D，最终队列等待 `0.80%`，GPU 1–5 利用率 `94–96%` |

<p align="center">
  <img src="./docs/assets/fig1_bpmon1_trajectory.svg" alt="BPMON1 2000-seed EMA Greedy Win-Rate Trajectory across Steps A to D" width="100%"/>
</p>

> **提示**：仓库内置完整的交互式双语项目网页（[`docs/index.html`](./docs/index.html)），支持 **中文 / English 一键切换**、多模式悬停轨迹曲线、McNemar 显著性对照表，以及 **80 张铁甲战士卡牌的 EMA Greedy vs 训练分布交互式检索引擎**。双击本地打开即可离线浏览，亦可一键发布到 GitHub Pages。

---

## 为什么做双策略解耦？（BiPolicy vs. AlphaDefect & SpireNet）

在爬塔类 Roguelike 卡牌游戏中，**单局战斗微操（Combat）**与**跨层构筑规划（Planning）**在时间尺度、信用分配跨度、探索需求与观测敏感度上高度异质：

- **Combat ($C$)**：每场战斗 20–80 步，高频局部战术决策（出牌、选目标、喝药水、保留防伤），适合高频样本与快速价值回传；
- **Planning ($P$)**：整局仅 40–65 步，超长视野战略决策（选牌、删牌、路线、商店、休息/锻造、遗物、事件），面临严重的稀疏探索与牌池固化陷阱。

| 架构与训练维度 | AlphaDefect（单策略基线） | SpireNet（当前公开 SOTA） | **BiPolicy-StS2（本项目）** |
| :--- | :--- | :--- | :--- |
| **策略拓扑** | 单体共享网络（Combat + Planning 混训） | 统一实体 Transformer（战斗/局外共用） | **显式解耦双策略**：Combat ($C$) + Planning ($P$) 各自独立 Critic & 独立超参 |
| **模型规模与表征** | Format-29 实体 Token + 5 个 `bind_pool` 汇总槽（`macro_attend=False`） | **全遗物独立 Token + `RelicMech` 计数器阈值** + 合并牌组 Token（含 `COUNT`） | 复用 Format-29 + `6L×256` 独立双 Transformer；手牌/敌人/药水/候选遗物为独立核心 Token，已持有遗物与牌组经残差 MLP `bind_pool` 汇入 5 槽 |
| **价值头与优化器** | HL-Gauss 分布式价值头 + Muon | 胜率/期望价值估计 | 独立 HL-Gauss（$[-2.5, 8.0]$ 区间守恒）+ 矩阵权值 Muon + 标量 AdamW |
| **跨幕信用分配** | 每场战斗按默认奖赏切分 | 端到端全轨迹 | **Act 3 双 Boss 零截断拼接轨迹** + **总奖赏守恒迁移**（B1 `+1.5→0.0`，B2 `+4.0→+5.5`，总和恒为 `7.08`） |
| **牌池探索机制** | 固定温度/熵正则 | 大规模训练采样 | **闭环牌池探索底线（CardLab）** + **Step D 均匀 3 卡消耗包（Exhaust Packs）** + **EMA Greedy 独立验收** |
| **推理方式** | 无树前向 | 单步前向 + 实时胜率预测 | **纯单步 EMA Greedy 前向**（零 MCTS / 零前瞻搜索） |

<p align="center">
  <img src="./docs/assets/fig3_bipolicy_architecture.svg" alt="BiPolicy-StS2 Decoupled Combat and Planning Architecture" width="100%"/>
</p>

> 详细的 Format-29 Tokenization、`bind_pool` 遗物与实体可见性机制、以及与 SpireNet 的自上而下架构对比，见技术报告 **[`docs/reports/01_architecture_and_obs.md`](./docs/reports/01_architecture_and_obs.md)**。

---

## 诊断驱动的研究闭环：从 80.15% 平台期到 87.00% 峰值

本项目最核心的经验并非“盲目调参或堆步数”，而是建立了一套**严格定量、反事实可复现的败局解剖工作流**。在 `v9732`（79.55%）到 `v10861`（80.15%）经历长达数亿步的平台停滞（McNemar `p=0.566`，无显著提升）后，我们对 435 场第三幕对局与 304 场第一幕对局做了 **100% 精确确定性回放**与 **2,576 次反事实重滚（Counterfactual Rerolls）**，彻底拆清了“战术能力上限”与“战略信用错配”：

<p align="center">
  <img src="./docs/assets/fig2_act_deaths_and_rerolls.svg" alt="Act Death Breakdown and v9732 Counterfactual Reroll Anatomy" width="100%"/>
</p>

### 关键实证发现

1. **第三幕双 Boss 是最大失血点，且并非 $C$ 的盲目猛攻，而是“截断 + B1 即时奖赏”诱导的短视**：
   - 在 `v9732` 败局中，$C$ 在 Boss 1 平均掉血 `48.3 HP`（胜局仅 `24.4`），`67.0%` 败局在 Boss 1 损失 $\ge 40$ 血量；进 Boss 2 时仅剩 `39.4 HP (43%)`。
   - **反事实重滚证明**：从 Boss 2 入口原封不动重滚 8 次，平均胜率已有 `45.0%`（仅 `27.5%` 是彻底无解的 `0/8` 绝境）；而从 Boss 1 入口整条双 Boss 链重滚，平均胜率跃升至 **`56.9%`**，绝境率骤降至 **`12.5%`**。
   - **价值校准（AUC）**：$V_C$ 在 Boss 2 首回合已达 **`0.9647` AUC**，而 $V_P$ 在 Boss 1 前仅 `0.8768`——说明 $P$ 与 $C$ 需要**跨双 Boss 的无截断连战回报**，并且把 Boss 1 的 `+1.5` 即时奖赏无损转嫁给最终通关的 Boss 2（`+4.0 → +5.5`，保持全局总奖赏 `7.08` 严格守恒以防破坏 HL-Gauss 支撑集）。
2. **第一幕死亡几乎全非“无解死局”，而是严重欠采样**：
   - 在 37 场第一幕精英败局和 64 场第一幕 Boss 败局中，反事实重滚平均胜率高达 **`76.0%`（精英）**与 **`76.4%`（Boss）**，`0/8` 绝境分别仅有 `2.7%` 与 `3.1%`！
   - 更关键的是：`73.0%`（27/37）的第一幕精英败局在进入精英房前**已被地图强制锁定单行线**，无法靠一步避战脱险；而在 Step C 之前，第一幕精英仅占全训战斗样本的 **~2%**！
3. **训练采样分布 vs. EMA Greedy 的“温度幻觉”**（Codex 在线卡牌遥测 `v13878`–`v15867`）：
   - 训练侧采用 $T_P = 0.9$ 的软采样，系统性放大了尾部弱牌的选中概率（例如 `PACTS_END` 训练选率 `4.84%` → EMA Greedy `0.00%`；`NOT_YET` `13.87%` → `3.22%`），同时将前 10 核心强牌的选率平均稀释了 `-5.28 pp`。
   - **经典案例 `OFFERING`（祭品）**：为何总选率只有 `86.7%` 而非 `100%`？逐局解剖 611 次候选发现，在**所有非 Boss 牌面**中 `OFFERING` 选率高达 **`98.92%`（92/93，0 次跳过）**；全部 81 次未选中有 **80 次**发生在 Boss 全金卡 3 选 1 牌面（让位给 `DEMON_FORM` 22 次、`STOKE` 22 次等），且**未选 `OFFERING` 的这 81 局最终胜率高达 `95.06%`**（反而高于选中的 `92.26%`）——这说明策略已学会精确的语境化取舍！

> 完整数据表与统计检验见 **[`docs/reports/02_failure_anatomy.md`](./docs/reports/02_failure_anatomy.md)**。

---

## Step A → Step D 完整训练配方（Recipe Ledger）

| 阶段 | 起止节点 | 核心机制变更 | 实证效果（固定 2,000 种子 BPMON1） |
| :--- | :--- | :--- | :--- |
| **Step 0 / Baseline** | `v1` → `v9732` | 基础双策略解耦（$C$/$P$ 异步）、Format-29 实体编码、Muon 优化、HL-Gauss | 快速爬升至 **79.55%**（`1,591/2,000`），进入第一阶段平台期 |
| **Step A / B** | `v9732` → `v10861` | 引入 8 个 NUMA 绑核 CPU 异构 Actor（`+6.66%` 吞吐）；单卡探索底线与进手打出率观测 | 胜率停留在 **79.85%–80.15%**（McNemar `p=0.566`，确认仅靠延长训练无法破局） |
| **Step C（核心突破）** | `v10861` → `v15488` | **四项解剖驱动改造齐发**：<br>① **Act 3 双 Boss 无截断连战轨迹**（$C$/$P$ 跨战回传）；<br>② **总奖赏守恒转移**（B1 `+1.5→0.0`，B2 `+4.0→+5.5`，总和恒 `7.08`）；<br>③ **定向练习份额重分配**（大幅拉高 Act 1 精英与 Act 3 双 Boss 练习占比）；<br>④ **闭环牌池探索底线（CardLab）** + 在线 EMA Greedy 80 卡遥测 | 连续击穿 82.95% → 83.55% → 85.00% → **历史峰值 87.00%（`v14411`）**！<br>配对 McNemar **`+6.85 pp (z=+6.69, p<1e-10)`**；第三幕条件通关率跃升至 **`93.60%`** |
| **Step D（构筑广度与算力拉满）** | `v15488` → `v16137+` | ① **均匀 3 卡消耗包（Exhaust Packs）**：`pack_share=0.5`、`acts=[1,2]`、13 张消耗体系协同池，将 `NOT_YET` 留作**EMA Greedy 侧未强迫对照组（Holdout）**；<br>② **10 张已激活卡牌退役**，保留 5 张单卡底线；$P$ 采样温度 `0.9 → 0.8`（`v15700+`），保持 `max_grad_norm=1.0`；<br>③ **Canonical Feature Cache + 1ms 交接修复**（`8854c0f`） | 稳态维持 **85.85%**（`v15867`，Act 1 精英死亡降至 **`27`**，Act 1 通关 **`95.70%`**）；<br>`DARK_EMBRACE` 在 EMA Greedy 首次破零（`0.0% → 0.8%`），`BARRICADE` 升至 `34.8%`；<br>吞吐从回退态 `4,353` 飙升至 **`5,328 dec/s`（+22.4%）**，队列等待仅 **`0.80%`** |

### 里程碑配对统计检验（Paired McNemar, N = 2,000）

| 对比里程碑 | 基准胜率 | 目标胜率 | 净差值 | 净赢 / 净输种子 | McNemar $z$ | 双尾 $p$ 值 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Seg B 平台停滞（`v9732 → v10861`） | 79.55% | 80.15% | +0.60 pp | 224 / 212 | +0.57 | 0.5655 |
| Step C 早期跃升（`v10861 → v11970`） | 80.15% | 82.95% | **+2.80 pp** | 233 / 177 | **+2.77** | 0.00568 |
| Step C 16h 进展（`v10861 → v12809`） | 80.15% | 83.55% | **+3.40 pp** | 257 / 189 | **+3.22** | 0.00128 |
| 击穿 85% 关口（`v10861 → v13614`） | 80.15% | 85.00% | **+4.85 pp** | 253 / 156 | **+4.80** | `2.0e-6` |
| **历史最高峰值（`v10861 → v14411`）** | 80.15% | **87.00%** | **+6.85 pp** | **278 / 141** | **+6.69** | **`< 1e-10`** |
| **Step D 最新稳态（`v10861 → v15867`）** | 80.15% | **85.85%** | **+5.70 pp** | **275 / 161** | **+5.46** | **`< 1e-7`** |

<p align="center">
  <img src="./docs/assets/fig4_infra_and_greedy_cards.svg" alt="6x RTX 4090D Throughput Progression and EMA Greedy Card Discovery" width="100%"/>
</p>

> 完整的配方推导（包含闭环探索底线数学、为何在 Muon 下提高 `max_grad_norm` 对矩阵权值是零操作、以及 6× 4090D 吞吐从 `3,710` 优化到 `5,328 dec/s` 的系统细节）见 **[`docs/reports/03_step_a_to_d_recipe.md`](./docs/reports/03_step_a_to_d_recipe.md)** 与 **[`diagnostics/STEPD_INFRA_REPAIR.md`](./diagnostics/STEPD_INFRA_REPAIR.md)**。

---

## 仓库目录结构（Repository Structure）

本仓库仅包含**纯净开源的代码、配置、诊断工具、单测与聚合实验数据**，严格不包含任何《杀戮尖塔 2》专有游戏资产（`sts2.dll` / `.pck`）、私有服务器凭据或大规模模型权重（`.pt`）。

```text
BiPolicy-StS2/
├── bprl/                      # 核心双策略 RL 库（36 个模块）
│   ├── model.py               # Format-29 实体编码器 + Combat/Planning 双策略网络与 HL-Gauss 头
│   ├── learner.py             # 异步 Learner、Canonical Feature Cache 与 Muon/AdamW 更新
│   ├── actor.py               # GPU/CPU 异构 Actor 推理循环、CUDA Graph 与变长注意力加速
│   ├── trajectory.py          # Act 3 双 Boss 无截断连战轨迹拼接与总奖赏守恒逻辑
│   ├── card_lab.py            # CardLab 闭环牌池探索底线 & Step D 3 卡消耗协同包
│   ├── card_explore.py        # 探索温度、采样底线与候选重加权
│   ├── returns.py             # V-trace / GAE 跨策略回报与优势计算
│   └── ...                    # config.py, optim.py, feature_cache.py, gpu_lease.py 等
├── configs/                   # Step 0 → Step A → Step C → Step D 全套可复现配置（10 个 JSON）
│   ├── cluster6-stepC.json
│   ├── cluster6-stepD-infra-canonical-20261209.json
│   ├── card_lab_cards.json    # 80 张铁甲战士卡牌配置与消耗包定义
│   └── hosts.example.json     # 集群主机配置模板（已脱敏）
├── eval/                      # 2,000 种子 BPMON1 确定性评测 & EMA Greedy 80 卡在线遥测
│   ├── eval_run.py            # EMA Greedy 确定性评估入口
│   ├── eval_watch.py          # 自动快照轮询评测守护进程
│   ├── card_metrics.py        # EMA Greedy 选率/持有率/胜率/进手打出率统计
│   └── official_card_studies.py
├── diagnostics/               # 定向练习分配、CPU 绑核布局与 6×4090D 吞吐基准工具
│   ├── allocate_practice.py
│   ├── generate_cpu_actor_layout.py
│   ├── bench_feature_cache.py
│   └── STEPD_INFRA_REPAIR.md  # Step D 背压回归定位与 Canonical Cache 修复实录
├── tests/                     # 17 套核心不变量与回归测试（轨迹、CardLab、缓存布局、评测指标）
├── scripts/
│   ├── train_pilot.py         # 训练主控入口
│   ├── train_watch.py         # 训练健康度监控
│   ├── generate_figures.py    # 从 docs/data/*.json 一键重绘 4 张出版级矢量 SVG
│   └── build_site_data.py     # 重新生成离线 data_bundle.js 并触发 SVG 更新
├── docs/                      # GitHub Pages 静态站点根目录（可直接开启 Pages -> main /docs）
│   ├── index.html             # 双语（中文 / EN）交互式项目主页面
│   ├── assets/                # style.css, app.js, data_bundle.js, fig1..fig4.svg
│   ├── data/                  # 聚合验证数据（bpmon1_curve, training_curve, greedy_cards, counterfactuals）
│   └── reports/               # 3 篇深度技术报告
├── requirements-bipolicy.txt
├── ACKNOWLEDGMENTS.md         # 对 AlphaDefect 与 SpireNet 的致谢与协议边界说明
└── LICENSE                    # MIT License
```

---

## 快速上手与复现指南（Quickstart & Reproduction）

### 1. 环境安装与本地单元测试

无需专有游戏文件即可在本地验证核心算法不变量、双 Boss 轨迹拼接、CardLab 消耗包逻辑、缓存布局与评测卡牌统计：

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-bipolicy.txt

# 将仓库根目录加入 PYTHONPATH 并运行核心单元测试
PYTHONPATH=. python3 tests/check_act3_chain.py
PYTHONPATH=. python3 tests/check_card_lab.py
PYTHONPATH=. python3 tests/check_deck_pack.py
PYTHONPATH=. python3 tests/check_eval_card_metrics.py
PYTHONPATH=. python3 tests/check_cache_layout.py
```

### 2. 重新生成全部矢量图表与离线网页数据包

所有图表（`docs/assets/fig1..fig4.svg`）均严格由 `docs/data/*.json` 中的原始聚合数据确定性生成，随时可一键复现：

```bash
python3 scripts/build_site_data.py
```

### 3. 本地预览或部署 GitHub Pages 项目网页

- **离线预览**：直接用浏览器打开 [`docs/index.html`](./docs/index.html)（所有 JSON 已内联至 `docs/assets/data_bundle.js`，支持 `file://` 零跨域完整交互）。
- **本地 HTTP 预览**：
  ```bash
  python3 -m http.server 8000 --directory docs
  # 访问 http://localhost:8000
  ```
- **发布为 GitHub Pages**：将本仓库推送至 GitHub 后，进入 **Settings → Pages → Build and deployment → Source: Deploy from a branch → Branch: `main` / Folder: `/docs`**，保存后 1 分钟即可上线交互式项目主页。

### 4. 完整训练环境对接说明

`bprl/` 通过 `bprl/bridge.py` 对接上游无头 *Slay the Spire 2* 仿真器进程（需用户自行合法拥有正版游戏及对应仿真桥接）。复制 `configs/hosts.example.json` 配置本地 GPU/CPU 节点后，即可使用 `configs/cluster6-stepD-infra-canonical-20261209.json` 等配置文件通过 `scripts/train_pilot.py` 启动训练。

---

## 坦诚记录：局限、负结果与开放前沿（Honest Limitations）

我们同样记录了本阶段尚未解决或出现负结果的实验现象，供后续研究者直接避坑：

1. **87.00% 峰值后的高位震荡**：`v14411`（87.00%）后 7 次快照回落并稳定在 `85.5%–86.0%`，尚未突破 87% 的上沿；Act 3 双 Boss 仍占剩余全部败局的一半以上（`v15867` 中占 `141/283 = 49.8%`）。
2. **Step D 消耗包仍处于早期窗口**：在算力回收前仅跑过 ~650 个 Step D 更新步（`v15488 → v15867`），虽然 `DARK_EMBRACE` 破零、`BARRICADE` 走高，但未强迫对照组 `NOT_YET` 在 EMA Greedy 上仍维持 `3.4%–3.8%`（对比 `v15221` 的 `6.7%`），长视野协同体系的真正收益仍需更长训练窗口验证。
3. **Muon 优化器下的梯度裁剪陷阱**：我们在实验中发现，由于 Muon 对二维矩阵权值天然执行正交化（Newton–Schulz），将 `max_grad_norm` 从 `1.0` 放宽至 `2.0/4.0` 对所有主干矩阵权重几乎是零操作（仅放大极少数标量/Embedding 参数），因此最终保留了经 AlphaDefect 验证的 `1.0`。
4. **遗物探索与多职业扩展**：当前全流程聚焦铁甲战士（Ironclad A10）卡牌维度探索；对于低出场率强力遗物与 Boss 遗物的定向探索（RelicLab），以及其余职业的迁移，留作下一阶段工作。

---

## 致谢（Acknowledgments）

本项目在基础设施、Format-29 实体表征、HL-Gauss 分布式价值头与评测方法论上深受 **AlphaDefect** 与 **[SpireNet](https://github.com/YuuLuo/spirenet)** 等开源社区先驱工作的启发与复现支持。详见 [`ACKNOWLEDGMENTS.md`](./ACKNOWLEDGMENTS.md)。
