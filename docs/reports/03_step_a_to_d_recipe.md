# 03 · Step A → Step D 完整训练配方与 6×4090D 算力工程实录

> 本文档浓缩整理 **BiPolicy-StS2** 从初始双策略基线（79.55%）经由 Step A/B、Step C 突破至 **87.00% 峰值**，再到 Step D 消耗包与底层吞吐修复（**5,328 dec/s**）的全部可复现配方与设计取舍。对应完整配置文件位于 [`configs/`](../../configs/)。

---

## 1. 阶段演进总览

| 阶段 | 配置文件 | 关键决策步数 | BPMON1 表现 | 里程碑意义 |
| :--- | :--- | :---: | :---: | :--- |
| **Step 0（基础双策略）** | `cluster6.json` | `v1` → `v9732` | 最高 **79.55%** | 验证 $C$/$P$ 显式解耦 + Format-29 + Muon + HL-Gauss 有效 |
| **Step A / B（异构吞吐 + 单卡观测）** | `cluster6-stepA.json` | `v9732` → `v10861` | 停滞 **79.85%–80.15%** | 8 核 NUMA 绑核 CPU Actor 提速 `+6.66%`；确认单纯续训已触及平台（`p=0.566`） |
| **Step C（四大解剖改造）** | `cluster6-stepC-cpu8.json` | `v10861` → `v15488` | 跃升至 **87.00%** 峰值（`v14411`） | 打破平台瓶颈，配对 McNemar **`+6.85 pp (z=+6.69, p<1e-10)`** |
| **Step D（3 卡消耗包 + 底层修复）** | `cluster6-stepD-infra-canonical-20261209.json` | `v15488` → `v16137+` | 稳态 **85.85%**（`v15867`） | 探索多卡协同体系；修复 Learner 队列背压，吞吐飙至 **`5,328 dec/s`** |

---

## 2. Step C：撬动 +6.85 pp 突破的四根杠杆

基于 `v9732` 的 2,576 次反事实重滚结果（见 [`02_failure_anatomy.md`](./02_failure_anatomy.md)），Step C 同步落地四项精准改动，且全部可经由单元测试验证（`tests/check_act3_chain.py`, `tests/check_step_c.py`, `tests/check_card_lab.py`）：

### 杠杆 ①：Act 3 双 Boss 无截断连战轨迹（`bprl/trajectory.py`）
- **原问题**：Boss 1 结束即切断战斗轨迹，导致 $C$ 在 Boss 1 中完全看不到“残血空药进 Boss 2 暴毙”的延迟后果。
- **改动**：在第三幕第一位 Boss 战结束后**不截断战斗轨迹**，将其无缝拼接至第二位 Boss 战，使 Boss 2 的胜负回报经由 V-trace / GAE 直接回传到 Boss 1 的每一次出牌、防御与留药决策。

### 杠杆 ②：总奖赏严格守恒迁移（Reward Conservation）
- **原问题**：Boss 1 通关的 `+1.5` 即时奖赏激励策略“不惜一切代价先赢 Boss 1”；但若直接删掉 `+1.5` 而不补偿，整局总回报上限下移，会震荡已收敛的 HL-Gauss 价值支撑区间（$[-2.5, 8.0]$）。
- **改动**：保持全局总奖赏 **`7.08` 严格守恒**，仅把 Boss 1 的即时奖赏无损转嫁至最终通关的 Boss 2：

| 奖赏项 | Step C 之前 | Step C 及之后 | 变化 |
| :--- | :---: | :---: | :---: |
| 逐层推进累计奖赏 | `+0.98` | `+0.98` | 不变 |
| Act 1 Boss 通关 | `+0.10` | `+0.10` | 不变 |
| Act 2 Boss 通关 | `+0.50` | `+0.50` | 不变 |
| **Act 3 Boss 1 通关** | **`+1.50`** | **`0.00`** | **`-1.50`** |
| **Act 3 Boss 2 终局胜利** | **`+4.00`** | **`+5.50`** | **`+1.50`** |
| **全局守恒总回报** | **`7.08`** | **`7.08`** | **零分布漂移** |

- **效果**：第三幕条件通关率从 `v10861` 的 `86.88%` 跃升至 `v14411` 的 **`93.60%`**（Boss 1 死亡 `42 → 16`，Boss 2 死亡 `182 → 93`）。

### 杠杆 ③：基于失血份额的定向练习重分配（`diagnostics/allocate_practice.py`）
- 针对“第一幕精英占训练战斗仅 `~2%` 却贡献 `~40` 场败局”的严重样本失衡，重新分配练习池份额，显著提高 **Act 1 精英** 与 **Act 3 双 Boss** 的训练暴露密度；
- **效果**：到 `v15867` 时，第一幕精英死亡由 `42` 降至 **`27`**（9 层前早精英仅 `9`），第一幕通关率升至 **`95.70%`**。

### 杠杆 ④：CardLab 闭环牌池探索底线（`bprl/card_lab.py`、`bprl/card_explore.py`）
- 纯贪心自博弈会迅速把大量中高门槛单卡的采样率压成 `0%`，形成不可逆的“没拿过 → 不会打 → 评估分低 → 更不拿”死锁。
- CardLab 为指定候选池维护闭环采样底线与统计计数，强制策略在训练期以受控低比例体验冷门单卡，并记录其真实进手打出率与胜率优势（`dAdv ± SE`），同时完全不污染确定性 EMA Greedy 评测。

---

## 3. Step D：从单卡探索升级为多卡协同（Exhaust Packs）

单卡探索底线存在一个天然局限：对于**多卡协同体系**（如铁甲战士的消耗流 `DARK_EMBRACE` + `FEEL_NO_PAIN` + `BURNING_PACT` + `TRUE_GRIT` + `BARRICADE`），每次孤立塞入 1 张组件卡缺乏配合，反而呈现负胜率。

Step D（`configs/cluster6-stepD-infra-canonical-20261209.json`）做出四项精准演进：
1. **均匀 3 卡消耗协同包（Exhaust Packs）**：在 Act 1–2（`acts=[1,2]`）以 `pack_share=0.5` 从 13 张消耗体系卡池中均匀抽取 3 卡组合注入训练，让策略能直接体验成套协同威力（详见 `tests/check_deck_pack.py`）；
2. **严格的 EMA Greedy Holdout 对照**：将 `NOT_YET` 移出强制池作为未干预对照组，并在**无温度污染的 EMA Greedy 侧**验收体系迁移效果；
3. **收敛与温度微调**：将已充分激活的 10 张单卡从单卡底线中退役（仅留 5 张）；自 `v15700` 起将规划温度 $T_P$ 从 `0.9` 下调至 `0.8`、`p.entropy_coef=0.05`，降低头部核心卡稀释；
4. **保留 `max_grad_norm=1.0`（重要负结果记录）**：实测验证由于 Muon 对二维矩阵权重强制执行 Newton–Schulz 正交化，把全局梯度上限从 `1.0` 提高到 `2.0/4.0` 对主干矩阵更新几乎是**零操作（no-op）**，仅会不必要地放大标量与 Embedding 步长，因此严格保持 AlphaDefect 验证过的 `1.0`。

---

## 4. 6× RTX 4090D 系统吞吐演进（3,710 → 5,328 dec/s）

为了让双策略实验在 6× RTX 4090D（GPU 0 专职 Learner，GPU 1–5 承载 30 个 GPU Actor + 主机 8 个 NUMA 绑核 CPU Actor）上实现极致迭代速度，团队完成了四轮系统级优化（详见 [`diagnostics/STEPD_INFRA_REPAIR.md`](../../diagnostics/STEPD_INFRA_REPAIR.md)）：

| 优化阶段 | 实测吞吐（`dec/s`） | 单更新耗时 | 队列等待占比 | 关键工程突破 |
| :--- | :---: | :---: | :---: | :--- |
| 初始 68h 基线（30 GPU Actors） | `3,710` | `36.3 s` | — | 基础异步架构 |
| Actor 编码复用 + 预计算索引 + 传输重叠 | `4,845` | `21.2 s` | `9.1%` | 消除重复编码与 H2D 串行等待 |
| 混合 30 GPU + 8 NUMA 绑核 CPU Actors | `5,105` | `19.7 s` | — | 配对实测 `+6.66%`（`4,959 → 5,289`） |
| Step D 初期队列背压回退（故障定位） | `4,353` | `24.5 s` | `20.3%` | Learner 组批停顿造成 GPU 1–5 出现 `22–23%` 空泡 |
| **Canonical Feature Cache + 1ms 交接（最终态）** | **`5,328`** | **`18.6 s`** | **`0.80%`** | **+22.4% 恢复，GPU 1–5 利用率稳定 `94–96%`，通过确定性逐位一致性检验** |

---

## 5. 可复现核心测试清单

本仓库 [`tests/`](../../tests/) 收录了 17 套核心不变量与回归脚本，涵盖整个 Step A–D 配方中最容易出错的环节：

- `check_act3_chain.py` / `check_returns.py`：验证 Act 3 双 Boss 无截断拼接与 `7.08` 总奖赏守恒；
- `check_card_lab.py` / `check_deck_pack.py` / `check_card_explore.py`：验证 CardLab 底线与 Step D 3 卡消耗包采样无偏性；
- `check_cache_layout.py` / `check_thread_scheduling.py` / `check_cpu_actor_layout.py`：验证 Canonical Feature Cache 布局与 8 核 NUMA 调度；
- `check_eval_card_metrics.py`：验证 EMA Greedy 80 卡选率、持有率、胜率与进手打出率口径一致性。
