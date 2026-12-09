# 01 · 架构设计、Format-29 实体表征与 SpireNet 对比

> 本文档系统梳理 **BiPolicy-StS2** 的双策略解耦架构（Combat $C$ + Planning $P$）、Format-29 18 类实体观测与 `bind_pool` 分流机制，以及与当前公开 SOTA **SpireNet** 的自上而下对比。

---

## 1. 为什么要做双策略显式解耦？

在《杀戮尖塔 2》（Ironclad Ascension 10）中，一局完整的爬塔包含两类在**时间尺度、动作语义、样本密度和信用分配跨度**上截然不同的决策：

| 维度 | 战斗策略 $C$（Combat Policy） | 规划策略 $P$（Planning Policy） |
| :--- | :--- | :--- |
| **覆盖场景** | 战斗内全部决策（出牌、选目标、喝/弃药水、战中选牌、结束回合）+ 战斗练习 | 局外宏观决策（选卡/跳过、地图寻路、商店买卖删卡、营火休息/锻造、事件、宝箱与 Boss 遗物） |
| **保留模块（`bprl/model.py`）** | `cand_mlp`, `value_mlp`, `value_hl`, `value_aux`, `fh_pred/fh_res`, `rcy_*`（二遍回灌）, `move_in/out` | `cand_mlp_m`, `value_mlp_m`, `value_hl_m`, `fut_*`（整局预生成内容编码，结构隔离仅进 Critic） |
| **每局步数与视野** | ~450–700 步（占全训 ~90%）；局部战斗生存 + Step C 后在 Act 3 双 Boss 间无截断连贯 | ~45–65 步（占全训 ~10%）；跨 3 幕 ~50 层的超长视野战略构筑 |
| **核心瓶颈** | 精确算伤/控血、低血防斩杀、Act 3 连战控血与留药 | 牌池探索固化、长视野协同构筑（如消耗流）、低血入精英前的路线避险 |

单体网络（Single-Policy）将两类决策混在同一套主干与更新步预算下时，面临两重冲突：
1. **梯度淹没**：90% 的高频战斗步主导共享参数更新，局外规划的稀疏战略梯度易被冲刷；
2. **超参耦合**：战斗微操需要较低噪声稳定评估套牌战力，而局外选牌需要独立采样温度（如 Step D 中 $T_P: 0.9 \to 0.8$）、独立熵系数（`p.entropy_coef=0.05`）与闭环探索底线（CardLab）。

因此，**BiPolicy-StS2** 使用两套独立参数、同为 `6L × d=256, 4 heads, FFN=1024`（Pre-LN，无位置编码）的实体 Transformer，并各自按角色裁剪不需要的分支模块。

---

## 2. Format-29 实体观测与 18 类 `TokenKind` 分流机制

BiPolicy-StS2 复用了 AlphaDefect 的 **Format-29 变长无槽位观测协议**（`header[34]` + `tok_ints[n,5]` + `tok_feats[n,30]` + `tok_priv[n,2]` + `cand_ints[m,5]` + `cand_feats[m,20]`，所有数值特征经 $\text{squash}(x)=\text{sign}(x)\ln(1+\min(|x|,10^4))$ 压缩）。

引擎对**每一张牌、每一件遗物、每一个敌人、每一个能力、每一瓶药水**都输出独立的一条 `Record`；进入网络后，在当前主跑配置 **`macro_attend=False`** 下，18 类 `TokenKind` 按 `token_role(kind, zone)` 分流到 **5 条路径**：

| 路径 | 涵盖对象（`TokenKind` / `Zone`） | 进入 6 层 Transformer 的方式 |
| :--- | :--- | :--- |
| **① 核心 Token（独立进 Self-Attention）** | `GLOBAL`、`CREATURE`（玩家与每个敌人）、`CARD`（手牌 `HAND`、供选择 `OFFER`、正在结算 `PLAY`、奖励组 `REWARD_GROUP1–3`、已知抽牌堆顶 `DRAW_TOP1–3`）、**供选择遗物 `RELIC(Zone.OFFER)`**、`POTION`（全部持有与货架药水）、`ORB`、`MAP_NODE`、`OPTION`、`ROUTE_SUMMARY`、`SELECT_PROMPT`、`SELECTED_CARD` | **每个对象独立占 1 个注意力 Token**，直接两两自注意力交互 |
| **② 5 个汇总槽（`bind_pool` 残差 MLP + 均值池化）** | 槽 0：`DRAW`（抽牌堆，按 `vocab_id` 排序防泄密）<br>槽 1：`DISCARD`（弃牌堆）<br>槽 2：`EXHAUST`（消耗堆）<br>槽 3：`DECK`（局外完整牌组）<br>槽 4：**`RELIC(Zone.ALLY)`（已持有的全部遗物）** | 每条记录先**逐条**通过残差 MLP `pt = pt + bind_pool_out(GELU(bind_pool_in(pt)))` 保留自身 ID/升级/附魔/遗物计数器交互，再在对应槽内求均值并加槽位嵌入与数量缩放 `mean(pt) + pool_emb[slot] + log1p(count)·pool_n[slot]`，作为 **5 个汇总 Token** 拼入 Transformer |
| **③ 归属绑定（`index_add` 到所属实体）** | `POWER`、`COMBAT_STAT`（经 `bind_pw` MLP）；`MOVE`（怪物未来 0–3 步招式预告，经 `move` MLP） | 不占独立注意力位，直接累加到 `owner` 指向的生物、卡牌或全局 Token 上 |
| **④ 全局累加** | `ENCOUNTER_POOL`（本幕各遭遇抽取袋精确概率） | 按 `enc_next`/`enc_bag`/`enc_seen` 三表加权累加到 `GLOBAL` Token |
| **⑤ 特权 Critic 隔离通道** | `FUTURE_CONTENT`（预生成遭遇/事件）、`tok_priv`（抽牌堆真实顺序等，仅训练开启，评估恒 0） | 在 `bprl/batches.py:collate_role` 中送入编码器前被**物理剔除**进 `CriticExtras`，策略 Actor 结构性不可见 |

> **关键工程真相（与诚实局限）**：
> - 引擎确实为每件遗物与每张卡生成独立记录，但为了控制序列长度且沿用 AlphaDefect 验证配置（AD DR #262 曾观测直接打开局外全牌组注意力退化），BiPolicy-StS2 主跑保持 `macro_attend=False`：**商店/奖励/宝箱里可选的遗物和牌是独立核心 Token，而已持有的 ~20 件遗物和 ~27 张局外牌组则经 `bind_pool` 压入 256 维均值池化槽**。
> - 这解释了为何高条件协同卡（如 `DARK_EMBRACE` 高度依赖牌组中的精确消耗密度）存在一定表征天花板，也为超越 87% 之后的下一代结构升级（解池化独立遗物/牌组 Token + C→P 卡牌表征共享）指明了最清晰的方向。

---

## 3. 候选打分、回灌、HL-Gauss 价值头与优化器

- **单选化候选打分**：所有合法动作输出为候选列表，拼接 `[h_A, h_B, act, g]`（$4\times 256=1024$ 维）经 2 层 MLP（`1024 → 512 → 1`）输出 logit 做 softmax，天然无需非法动作 Mask。
- **战斗策略二遍回灌（Recycle，仅 $C$ 网启用）**：先 `no_grad` 计算首遍候选分布与步熵统计，回灌注入编码后再跑第二遍修正分布。
- **HL-Gauss 分布式价值头**：将回报离散化到 $[-2.5, 8.0]$ 区间的高斯平滑分箱上以交叉熵训练，在 `v9732` 第三幕 Boss 2 首回合中 $V_C$ 的胜负区分 **AUC 达 `0.9647`**。
- **混合优化器（Muon + AdamW）**：Transformer 主干二维矩阵权重采用 **Muon**（Newton–Schulz 正交化动量），Embedding/Norm/Bias/标量头采用 **AdamW**（`bprl/optim.py`）。
- **纯单步无树推理**：全部 2,000 种子 `BPMON1` 基准采用训练权重 EMA 的确定性 `argmax` 前向，零 MCTS、零前瞻搜索。

---

## 4. 与公开 SOTA（SpireNet）的自上而下对比

| 对比维度 | AlphaDefect（单体基线） | SpireNet（公开 SOTA + Advisor Mod） | **BiPolicy-StS2（本项目）** |
| :--- | :--- | :--- | :--- |
| **策略拓扑** | 单体网络（战斗与局外共用主干） | 统一实体 Transformer + 独立实机胜率预测头（`pwin_logit` BCE） | **显式解耦双网**：独立 Combat ($C$) + 独立 Planning ($P$)，按角色模块裁剪 |
| **已有遗物与牌组表征** | Format-29，`macro_attend=False`（5 个 `bind_pool` 均值池化槽） | **全遗物独立 Token + `RelicMech`**（316 件遗物离散计数器阈值）+ 合并牌组 Token（含 `COUNT`） | 同 AlphaDefect Format-29 与 5 个 `bind_pool` 槽（`macro_attend=False`） |
| **价值头与胜率预测** | HL-Gauss（$[-2.5, 8.0]$ 期望回报） | 实机 Mod 实时展示标定胜率 $P(\text{Win}\mid s)$ | 独立 $V_C / V_P$ HL-Gauss（Act 3 Boss 2 入口 $V_C$ AUC = `0.9647`） |
| **跨幕信用与牌池探索** | 标准战斗截断 + 固定探索 | 大规模自博弈训练 | **Act 3 双 Boss 无截断拼接 + `7.08` 守恒奖赏迁移 + CardLab / Step D 3 卡消耗包 + EMA Greedy 80 卡遥测** |
| **算力定位** | 中小集群 | 大规模多角色训练 | **6× RTX 4090D** 极致压榨（`5,328 dec/s`，`2.12B` 决策），Ironclad A10 达 **87.00% 峰值** |
