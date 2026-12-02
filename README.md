# InfoBudget-Search-R1 · 成本与信息增益感知的多轮搜索 Agentic RL

> 基于 [Search-R1](https://github.com/PeterGriffinJin/Search-R1)（GRPO + Retrieved Token Masking）与 [Datawhale Agentic RL Lab](https://github.com/datawhalechina/agentic-rl-lab) 实现扩展，在 NQ + HotpotQA 混合数据与 DeepSeek 实时搜索环境下微调 **Qwen3.5-4B**，通过**分段预算惩罚、EM/Token-F1 混合奖励、URL 零信息增益惩罚**以及**搜索缓存与报错熔断器**，解决原生无成本约束 RL 的 **Over-search 坍缩**问题，实现准确率与检索成本的帕累托占优。

## 核心实验结果（固定 70 题 · 7 基准独立评测）

![EM 与 Token-F1 对比平均搜索次数的帕累托图](images/ablation_pareto.png)

![单跳与多跳题型的自适应搜索分化与准确率对比](images/ablation_hop_breakdown.png)

同随机种子（`seed=42`）、同 DeepSeek Search 后端（Top-3 snippet）下的 7 组控制变量消融结果（完整轨迹见 `eval_result/`）：

| 模型版本 | Macro EM | Token-F1 | 单跳 EM / 均搜 (30Q) | 多跳 EM / 均搜 (40Q) | 格式率 | 总搜索数 (均搜) | 搜满 4 次比例 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base (`Qwen3.5-4B`)** | 42.86% (30/70) | 48.61% | 30.0% / 1.13 | 52.5% / 2.23 | 81.43% | 123 (1.76) | 14.3% |
| **Vanilla (Step 15)** | 41.43% (29/70) | 46.17% | 40.0% / 1.57 | 42.5% / 2.25 | 98.57% | 137 (1.96) | 5.7% |
| **Vanilla (Step 20 · 过搜坍缩)** | 15.71% (11/70) | 17.89% | 10.0% / 3.90 | 20.0% / 3.70 | 45.71% | 265 (3.79) | 80.0% |
| **Linear λ=0.08 (Step 20)** | 31.43% (22/70) | 38.53% | 33.3% / 1.00 | 30.0% / 1.00 | 98.57% | 70 (1.00) | 0.0% |
| **Budget-Aware (Step 20)** | 34.29% (24/70) | 41.94% | 40.0% / 1.10 | 30.0% / 1.77 | 100.00% | 104 (1.49) | 1.4% |
| **InfoBudget (Step 20 · 最优)** | **47.14% (33/70)** | **52.29%** | **36.7% / 1.03** | **55.0% / 2.12** | **98.57%** | **116 (1.66)** | **7.1%** |
| **InfoBudget (Step 30)** | 41.43% (29/70) | 50.62% | 33.3% / 2.07 | 47.5% / 2.48 | 95.71% | 161 (2.30) | 11.4% |

### 关键结论
- **相比 Base**：Macro EM **42.86% → 47.14%（+4.28 pp）**，Token-F1 **48.61% → 52.29%（+3.68 pp）**，格式合规率 **81.43% → 98.57%**，同时均搜略降（1.76 → 1.66）且搜满上限比例减半。
- **相比同步数原版 Search-R1（Step 20）**：彻底根治过搜坍缩，EM 提升 **+31.43 pp**，格式率提升 **+52.86 pp**，总搜索调用次数减少 **56.2%**（265 → 116）。
- **自适应检索分化**：单跳题自动压缩至 **1.03 次**搜索（EM +6.7 pp vs Base），多跳题保留 **2.12 次**搜索空间（EM 达到 55.0%，优于 Base 的 52.5%）。

## 演进逻辑与核心改动

1. **问题定位（Vanilla Step 16–20 过搜坍缩）**：原生结果奖励对搜索次数零约束，训练后期多搜轨迹偶然答对形成正反馈，导致 Step 20 时 80% 题目撞满 4 次搜索上限、输入 Token 翻倍、来不及输出 `Answer:` 而格式崩盘。
2. **分段预算条件惩罚（`reward.py`）**：
   - **仅在答对时扣除步数成本**（答错不叠扣，防止模型宁愿 0 搜瞎猜引发 Under-search 坍缩）；
   - 针对线性惩罚（`λ=0.08`）将多跳题误压至 `1.00` 次的问题，升级为分段预算：`free_search_budget = 2` 内极轻罚（`0.01/次`）保留多跳空间，超预算后重罚（`0.08/次`）抑制死循环。
3. **EM + Token-F1 混合奖励 & URL 零信息增益惩罚（`reward.py` / `rollout.py`）**：
   - 使用 `0.7 × EM + 0.3 × Token-F1` 缓解稀疏奖励退化组（同时评测口径仍严格保持标准 EM）；
   - 追踪单条轨迹已召回的证据 URL 集合，对返回 **0 条新证据**的无效搜索直接扣分（`0.10/次`），弥补字面 Jaccard 去重易被同义改写绕过的缺陷；配合 `lr=2e-5` 避免无 KL 约束下 CoT 推理链被压缩。
4. **训练工程防护（`search.py` / `train.py`）**：
   - **线程安全 Query 缓存**：对 GRPO 同题 8 条轨迹中的重复查询 0ms 命中并统计 `search/cache_hit_rate`，降低搜索 API 成本与延迟；
   - **单步搜索报错熔断器**：按步计算增量 `search/step_error_rate`，超过阈值（默认 25%）立即跳过远端 `forward_backward` 并中止训练，避免外部 API 欠费或限流静默污染权重。

## 快速复现与验证

```bash
# 1. 安装依赖与单元测试
uv sync
uv run python -m unittest test_reward.py -v

# 2. 基于已有 7 份实测 JSONL 一键复现消融表与高清图（无需 API Key）
uv run python analyse_ablation.py

# 3. 准备数据并运行 InfoBudget 最优配置训练（需配置 .env 中的 DEEPSEEK_API_KEY 并登录 PyTRIO/SwanLab）
cp .env.example .env
uv run python prepare_data.py
uv run python train.py \
  --max-steps 30 \
  --questions-per-batch 8 \
  --group-size 8 \
  --save-every 10 \
  --learning-rate 2e-5 \
  --base-model Qwen/Qwen3.5-4B \
  --search-backend deepseek \
  --f1-weight 0.3 \
  --free-search-budget 2 \
  --search-cost-penalty 0.01 \
  --over-budget-penalty 0.08 \
  --zero-gain-penalty 0.10 \
  --duplicate-query-penalty 0.05 \
  --run-name search-r1-qwen35-4b-deepseek-infobudget-lr2e5 \
  --swanlab-mode online
```

## 致谢与来源说明

本项目基于 [PeterGriffinJin/Search-R1](https://github.com/PeterGriffinJin/Search-R1) 论文方法及 [datawhalechina/agentic-rl-lab](https://github.com/datawhalechina/agentic-rl-lab) 的 PyTRIO 复现框架扩展实现，重点新增了成本与信息增益感知奖励体系、搜索缓存与熔断防护以及 7 组控制变量消融评测。遵循 Apache-2.0 协议开源。
