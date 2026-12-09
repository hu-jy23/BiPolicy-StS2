# Acknowledgments & Attribution

**BiPolicy-StS2** builds directly upon the Slay the Spire 2 RL research community and its open infrastructure. We gratefully acknowledge:

1. **AlphaDefect (`sts2rl` & Headless .NET 9 Host)**
   - The headless `sts2.dll` (v0.114.0) environment protocol (`sts2env`), Format-29 observation schema, curriculum skeleton, HL-Gauss distributional value loss, and Muon/Adam hybrid optimizer design originate from AlphaDefect.
   - All proprietary Slay the Spire 2 game binaries (`sts2.dll`, `.pck`, game assets) are **strictly excluded** from this repository. Users reproducing training must supply their own legally owned copy of *Slay the Spire 2* and the compatible headless host.

2. **SpireNet & SpireAdvisor (`YuuLuo/spirenet`, `YuuLuo/spire-advisor`)**
   - Used as the external SOTA architectural and empirical benchmark (Ironclad A10 Act 1 survival rate, unified Entity Transformer + `RelicMech` representation comparison, and auxiliary `pwin_logit` head reference).

3. **Multi-Agent Engineering Workflow**
   - This project was engineered, diagnosed, and operated through a structured human-led multi-agent collaboration (**Owner** as final decision-maker, **Claude** for training architecture & Step A–D recipe execution, **Codex** for 6× 4090D systems/throughput engineering, BPMON1 eval-speed & inline EMA Greedy card telemetry, and **Gemini** for counterfactual failure anatomy, architecture/SOTA auditing & publication reporting).
