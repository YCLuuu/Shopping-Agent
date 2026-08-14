# Shopping GRPO 长程购物 Agent 实验步骤

本文档基于仓库源码整理，覆盖 **环境配置 → 数据准备/下载 → 代码运行（Baseline / SFT / GRPO）→ 评估** 的完整实验流程。所有命令均在**仓库根目录**（包含 `scripts/`、`configs/`、`data/` 的目录）下执行。

> 注意：本项目的运行脚本均为 `bash` 脚本，官方环境要求为 **Linux + NVIDIA GPU**。Windows 用户建议通过 WSL2 或 Docker/Linux 容器执行。

---

## 1. 项目简介与总体流程

项目面向长程购物 Agent，提供一条可复现的后训练流水线：

```text
教师模型采集轨迹 → Reward v3 验收过滤 → Action-only SFT 数据
  → LoRA SFT → veRL 在线 GRPO → 冻结 200 题 Benchmark 统一评估
```

| 阶段 | 目标 | 入口脚本 |
|---|---|---|
| Baseline | 评估原始基座模型的工具使用能力 | `bash scripts/baseline.sh` |
| SFT | 从验收合格的教师轨迹学习合法、完整的购物行为 | `bash scripts/sft.sh` |
| GRPO | 在真实环境 Rollout 中优化 Reward v3 | `bash scripts/grpo.sh` |
| Evaluation | 用同一套 200 道留出任务公平比较三个模型 | `bash scripts/evaluate.sh <NAME>` |

核心组件：

- 环境：内置 ShopSimulator Environment v2.1（含商品数据与 Reward v3），源码位于 `environments/ShopSimulator/`；
- 训练：Transformers + PEFT 做 LoRA SFT，veRL 0.8.0 做在线 GRPO；
- 推理/评估：vLLM 提供 OpenAI 兼容服务，评估脚本在 ShopSimulator 中执行确定性 Rollout。

---

## 2. 环境配置

### 2.1 硬件与软件要求

| 项目 | 要求 |
|---|---|
| 操作系统 | Linux（建议 Ubuntu 22.04+） |
| GPU | NVIDIA GPU，且驱动兼容 CUDA |
| Python | 主环境 3.12；ShopSimulator 隔离环境 3.10（由脚本自动创建） |
| 包管理器 | [`uv`](https://docs.astral.sh/uv/) |
| 磁盘空间 | 约 25 GB（依赖、模型权重、运行产物） |
| GPU 显存 | SFT 配方约 48 GB 起（参考运行峰值约 89 GiB）；GRPO 配方按单张 96 GB GPU 验证 |
| 网络 | 可访问 Hugging Face 下载模型权重；重新采集数据时需要可访问的教师模型 API |

### 2.2 一键安装

```bash
bash scripts/setup.sh
```

该脚本依次完成：

1. `uv sync --python 3.12 --extra sft --extra grpo`：安装主环境（Python 3.12），包含 SFT、veRL、vLLM、Ray 等锁定版本依赖；
2. 创建隔离的 ShopSimulator 环境（`.venv-shopsim`，Python 3.10）并按 `environments/ShopSimulator/shop_env/requirements.txt` 安装依赖；
3. 解压商品数据 `fine_items_eval_train_all.json.gz` → `items_eval_train.json`，并校验 SHA-256；
4. 构建搜索索引 `shop_env/search_engine/products.sqlite3`；
5. 应用经版本与哈希校验的 veRL 动态采样补丁（`patches/verl-0.8.0-shopping-dynamic-sampling.patch`），补丁标记为 `SHOPPING_GRPO_DYNAMIC_SAMPLING_PATCH_V3`。

安装成功会输出：

```text
Shopping Agent training environment is ready.
Product SHA-256: 57b10950...
Index: environments/ShopSimulator/shop_env/search_engine/products.sqlite3
```

### 2.3 验证安装（可选）

纯 CPU 契约检查（不需要模型和环境服务）：

```bash
uv run shopping-grpo smoke
```

安装开发依赖并运行测试：

```bash
uv sync --extra dev
uv run pytest tests/ -q
```

测试覆盖环境契约、Reward 汇总、GRPO 启动参数、Wheel 安装、SFT 数据构建、离线评估等核心逻辑。

---

## 3. 数据下载与准备

### 3.1 仓库自带数据

Benchmark、SFT、GRPO 数据均已随仓库提供，无需单独下载；对应的 `metadata.json` 记录了行数与 SHA-256 哈希。

| 阶段 | 文件 | 行数 |
|---|---|---:|
| SFT 训练 | `data/sft/train.jsonl` | 800 |
| SFT 验证 | `data/sft/validation.jsonl` | 200 |
| GRPO 训练 | `data/grpo/train.parquet`（另有 `train.jsonl`） | 1000 |
| GRPO 验证 | `data/grpo/validation.parquet`（另有 `validation.jsonl`） | 50 |
| Benchmark | `data/evaluation/tasks.jsonl` | 200 |

要点：

- 各数据集 task_id 两两不相交（SFT / GRPO / Final-200 互不重叠），防泄漏；
- Final-200 只公开任务 ID（如 `{"task_id": 8187}`），评估时由代码从 ShopSimulator 中恢复私有 TaskFacts；
- 商品数据由 `scripts/setup.sh` 自动解压并校验（SHA-256：`57b10950a0064d16c81535a1d764a75879a508d250dde8a2a1787c5e6045559f`）；
- 环境契约（版本、Reward 参数、运行时文件哈希）冻结在 `data/environment.json`，GRPO 启动前会做 preflight 校验。

### 3.2 模型权重下载

基座模型 `Qwen/Qwen3.5-2B` 会在首次启动 vLLM 服务或训练时自动从 Hugging Face 下载。

```bash
# 若模型需要登录或网络受限，先配置
huggingface-cli login          # 或 export HF_TOKEN=hf_xxx
# 国内网络可配置镜像
export HF_ENDPOINT=https://hf-mirror.com
```

SFT 训练与 GRPO 训练还需使用仓库固定的 Transformers 版本（Git revision `7ea2320c76117e6742364808a666ef6f2fb40a67`），由 `uv.lock` 锁定，安装阶段自动完成。

### 3.3 重新采集 SFT 数据（可选）

仓库中的 SFT 数据由教师模型 `deepseek-v4-flash` 在 ShopSimulator v2.1 中采集生成（原始 2,498 条轨迹，1,026 条通过严格验收，冻结使用 1,000 条）。如需重新采集：

```bash
export OPENAI_BASE_URL=https://your-provider.example/v1
export OPENAI_API_KEY=your-key

python scripts/collect_sft_data.py \
  --tasks data/grpo/train.jsonl \
  --output-dir outputs/sft-collection \
  --model deepseek-v4-flash \
  --target-accepted 1000 \
  --workers 4
```

说明：

- 采集过程会自动剔除 `data/evaluation/tasks.jsonl` 中的留出任务 ID，保证不泄漏；
- `raw.jsonl` 为可断点续跑的原始数据，重复执行同一命令会跳过已完成的任务；
- 产物包括 `raw.jsonl`、`accepted.jsonl`、`rejected.jsonl`、`reject_stats.json`、`sft.jsonl`、`train.jsonl`、`validation.jsonl`、`metadata.json`；
- 若只想在不调用教师 API 的情况下重建派生文件，运行：

```bash
python scripts/collect_sft_data.py --build-only --output-dir outputs/sft-collection
```

- 只有经过审查后才将新的 `train.jsonl` / `validation.jsonl` 覆盖到 `data/sft/`，教师原始响应应保留在 `outputs/` 中，不要提交。

---

## 4. 代码运行

### 4.0 启动 ShopSimulator 环境（必须先启动）

在第一个终端运行并保持：

```bash
bash scripts/start_environment.sh
```

服务默认监听 `http://127.0.0.1:5700`。若环境未安装会提示先执行 `bash scripts/setup.sh`。

可先做一次冒烟测试确认环境可用：

```bash
python scripts/smoke_shop_env.py --base-url http://127.0.0.1:5700
```

### 4.1 启动模型服务（Baseline / 评估前）

```bash
bash scripts/serve_model.sh Qwen/Qwen3.5-2B
```

脚本使用 vLLM 启动 OpenAI 兼容服务：

- 端口：`8000`（可用 `LLM_PORT` 修改）；
- 服务名：`shopping-agent`（可用 `SERVED_MODEL_NAME` 修改）；
- 参数：`--max-model-len 24576 --enable-auto-tool-choice --tool-call-parser qwen3_coder`。

> 训练前请先停止模型服务，释放 GPU 显存。

### 4.2 Baseline 评估

第三个终端执行：

```bash
bash scripts/baseline.sh
```

等价于 `bash scripts/evaluate.sh baseline`，产物写入：

```text
outputs/evaluation/baseline/
  trajectories.jsonl    # 200 题原始 Rollout 轨迹
  summary.json          # 确定性指标汇总
```

### 4.3 LoRA SFT 训练与评估

训练并合并 LoRA：

```bash
bash scripts/sft.sh
```

内部依次执行：

```bash
python scripts/train_lora_sft.py \
  --model Qwen/Qwen3.5-2B \
  --train data/sft/train.jsonl \
  --validation data/sft/validation.jsonl \
  --output outputs/models/sft-lora \
  --dtype auto \
  --gradient-checkpointing \
  --attention-implementation sdpa

python scripts/merge_lora_adapter.py \
  --base-model Qwen/Qwen3.5-2B \
  --adapter outputs/models/sft-lora \
  --output outputs/models/sft-merged \
  --bf16
```

默认配方：

| 设置 | 值 |
|---|---|
| 最大序列长度 | 24,576 |
| Epochs | 3 |
| Per-device batch / 梯度累积 | 1 / 8 |
| 学习率 | 1e-4 |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 |
| 梯度检查点 / Attention | 开启 / SDPA |

产物：`outputs/models/sft-lora/`（LoRA adapter + `train_summary.json`）、`outputs/models/sft-merged/`（合并后的完整模型）。

评估 SFT 模型：

```bash
bash scripts/serve_model.sh outputs/models/sft-merged
bash scripts/evaluate.sh sft
```

### 4.4 GRPO 训练、导出与评估

GRPO 从合并后的 SFT 模型出发，veRL 在 ShopSimulator 中为每个 Prompt 在线生成 4 条轨迹，用确定性 Reward v3 优化策略。

先查看完整解析后的启动命令（不会启动 CUDA/Ray）：

```bash
bash scripts/grpo.sh --dry-run
```

正式训练：

```bash
bash scripts/grpo.sh
```

默认配置见 `configs/grpo.yaml`，关键参数：

| 设置 | 值 |
|---|---|
| Rollouts per prompt | 4（温度 0.7 / top-p 0.9） |
| Train / Val batch | 2 / 2 |
| Policy 学习率 | 1e-6 |
| LoRA rank / alpha | 16 / 32 |
| 最大模型长度 | 24,576 |
| 最大训练步数 / 保存间隔 / 验证间隔 | 500 / 50 / 50 |
| 动态采样 | 最多 3 个生成批次；最多连续跳过 10 次更新 |

启动前会自动执行 `scripts/check_grpo_runtime.py` preflight，校验：

- 版本锁定：verl 0.8.0、vllm 0.25.1、torch 2.11.0、transformers（固定 revision）、ray 2.56.1、tensordict 0.10.0、numpy 2.2.6、swanlab 0.9.1；
- CUDA 可用性与 Python 3.12；
- 环境 manifest（`data/environment.json`）与运行时文件哈希；
- veRL 动态采样补丁标记是否已应用；
- 内存预算（prompt + response ≤ 24,576 token）等。

训练产物与日志写入 `outputs/models/grpo/`（含 `training_diagnostics.jsonl`），checkpoint 按 `global_step_*` 命名。

按验证集指标选择 checkpoint 后导出 actor 权重（参考报告使用 step 100）：

```bash
bash scripts/export_grpo.sh \
  outputs/models/grpo/global_step_100/actor \
  outputs/models/grpo-merged
```

评估 GRPO 模型：

```bash
bash scripts/serve_model.sh outputs/models/grpo-merged
bash scripts/evaluate.sh grpo
```

高级参数覆盖（Hydra），例如只训练 20 步：

```bash
bash scripts/grpo.sh -- \
  trainer.total_training_steps=20 \
  trainer.save_freq=10
```

可选 SwanLab 在线日志：

```bash
export SWANLAB_API_KEY=...
bash scripts/grpo.sh --logger swanlab
```

### 4.5 离线评估已保存轨迹（不启动模型/环境）

对已有的轨迹 JSONL 做规范化与确定性指标汇总：

```bash
uv run shopping-grpo evaluate outputs/evaluation/sft/trajectories.jsonl
```

示例轨迹见 `examples/trajectories.jsonl`。

---

## 5. 评估

### 5.1 用户入口：`evaluate.sh`

```bash
bash scripts/evaluate.sh <NAME>
```

其中 `<NAME>` 为实验标签（如 `baseline`、`sft`、`grpo`），输出目录默认为 `outputs/evaluation/<NAME>/`（可用 `EVAL_OUTPUT_DIR` 覆盖）。

评估协议（三个模型完全一致）：

| 设置 | 值 |
|---|---|
| Benchmark | 冻结 200 题（SHA-256 `2c4ff070...`） |
| 每题 Rollout 次数 | 1（确定性） |
| 温度 / top-p | 0.0 / 1.0 |
| 最大环境步数 | 35 |
| 每回合最大生成 token | 512 |
| 上下文窗口 / 安全余量 | 24,576 / 512（不压缩） |
| 搜索观察预算 | top 20，1,536 token |
| 商品详情观察预算 | 4,096 token |

### 5.2 确定性指标（`summary.json`）

汇总脚本固定以 **200 题为分母**，即使有失败、缺失或 `not_judged` 任务也不剔除。主要指标：

| 指标 | 含义 |
|---|---|
| `strict_success_rate` | 严格成功：完整 `gold_purchase` 终局且 `reward_valid=true` |
| `purchase_success_rate` | 购买成功（gold + 合格替代品） |
| `gold_purchase_rate` | 命中目标商品的比例 |
| `mean_final_reward` | 平均 Reward v3 终局奖励 |
| `done_rate` | 正常终止（done）比例 |
| `reward_type_counts` | 各终局类型计数（gold / alternative / wrong / repeat_loop / max_steps 等） |
| `average_steps` / `guard_reason_counts` | 平均步数 / Action Guard 拒绝原因分布 |
| `context_projection` | 观察截断、上下文溢出等基础设施指标 |

Reward v3 终局奖励（见 `data/environment.json`）：

| 终局类型 | 奖励 |
|---|---:|
| gold_purchase（完全命中目标商品） | 1.0 |
| valid_alternative_purchase（合格替代品） | 0.55 |
| partial_alternative_purchase（部分满足，上限） | 0.25 |
| wrong_purchase | -0.85 |
| early_abstain（过早放弃） | -0.35 |
| graceful_stop（证据充分的合理终止） | -0.15 |
| repeat_loop（重复循环） | -0.65 |
| max_steps（耗尽步数） | -0.5 |
| reward_unverifiable | 0.0（`reward_valid=false`） |

### 5.3 正式评估管线：双 LLM Judge

除确定性指标外，正式评估还包含两个 LLM-as-Judge 角色（完整协议见 `docs/evaluation.md`）：

1. **Rubric Curator（DeepSeek V4 Flash）**：从代码生成的候选约束中挑选用户真实表达的约束，生成冻结的逐任务 Rubric，三个模型共用同一份；
2. **Trajectory Judge（DeepSeek V4 Pro）**：基于「用户 Query + 冻结 Rubric + Actor 可见轨迹 + 白名单行为指标」逐条判定需求满足情况，并对搜索策略、候选利用、证据核验、决策质量、终止效率五个维度打 0/1/2 分。

关键隔离规则：

- Pro 看不到 Reward 分数、Gold 私有字段、原始 Observation、成功标签及其他模型结果，防止按答案倒推打分；
- 四个面板（Reward/终局、Rubric、轨迹质量、确定性行为）独立汇报，不合成总分；
- `infrastructure_invalid` 的任务直接标记为 `not_judged`，但仍保留在 200 题分母中。

正式运行产物（`outputs/` 下）：

```text
shared/task_facts.jsonl
shared/rubric_candidates.jsonl
shared/rubrics.jsonl
<MODEL>/trajectories.jsonl
<MODEL>/preprocessed.jsonl
<MODEL>/judge_requests.jsonl
<MODEL>/judges.jsonl
<MODEL>/evaluations.jsonl
<MODEL>/evaluation_summary.json
model_comparison.json
```

可交互查看 [Final-200 Benchmark Dashboard](docs/evaluation-dashboard.html)，三模型逐题对比见 [experiments/comparison.md](experiments/comparison.md)。

### 5.4 参考实验结果

三模型在同一 200 道留出任务上各做一次确定性 Rollout：

| 模型 | Done | 严格成功 | 购买成功 | 平均 Reward | 平均步数 | Guard 拒绝 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.5-2B Baseline | 18.0% | 0.0% | 0.0% | -0.1105 | 5.875 | 752 |
| LoRA SFT | 96.5% | 60.5% | 60.5% | 0.4729 | 12.335 | 52 |
| GRPO step 100 | 96.5% | 62.0% | 62.5% | 0.5158 | 11.850 | 38 |

结论：SFT 带来主要能力提升（学会合法工具调用与正确终止），GRPO 在此基础上进一步减少错误购买、循环与 Guard 拒绝。

---

## 6. 常用环境变量

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `BASE_MODEL` | `Qwen/Qwen3.5-2B` | SFT 基座模型 |
| `SHOPSIM_BASE_URL` | `http://127.0.0.1:5700` | ShopSimulator 服务地址 |
| `LLM_BASE_URL` | `http://127.0.0.1:8000/v1` | 模型服务地址 |
| `LLM_API_KEY` | `EMPTY` | 本地 vLLM 传 EMPTY |
| `SERVED_MODEL_NAME` | `shopping-agent` | vLLM 服务名 |
| `LLM_PORT` | `8000` | vLLM 端口 |
| `SFT_ADAPTER_DIR` | `outputs/models/sft-lora` | SFT adapter 输出 |
| `SFT_MERGED_DIR` | `outputs/models/sft-merged` | 合并模型输出 |
| `EVAL_OUTPUT_DIR` | `outputs/evaluation/<NAME>` | 评估输出目录 |

模板见 `.env.example`。

---

## 7. 耗时参考与故障排查

### 7.1 耗时参考（单张 RTX 6000 96 GB）

| 阶段 | 耗时 |
|---|---:|
| SFT（3 epoch） | 约 3 小时（峰值显存约 89 GiB） |
| GRPO step 0–4（含 Ray 启动） | 约 140 秒/步 |
| GRPO 稳定期 | 约 73–120 秒/步 |
| GRPO 100 步 | 约 3–4 小时 |
| GRPO 完整 500 步 | 约 14 小时 |
| 200 题评估（Base） | 约 20 分钟 |
| 200 题评估（SFT/GRPO） | 约 40–60 分钟 |
| LLM Judge 评分 200 条轨迹 | 约 30–60 分钟 |

### 7.2 常见问题

| 现象 | 原因与处理 |
|---|---|
| `uv is required` | 未安装 uv，先安装 uv 再执行 `bash scripts/setup.sh` |
| 商品数据 SHA-256 不匹配 | 环境文件被改动或损坏，从仓库恢复 `fine_items_eval_train_all.json.gz` 后重新 setup |
| `veRL patch marker is missing` | 补丁未应用，重跑 `bash scripts/setup.sh` 或 `python scripts/apply_verl_dynamic_sampling_patch.py` |
| `output directory must be new or empty` | GRPO 输出目录已存在内容，换新目录或清空 `outputs/models/grpo` |
| `CUDA is unavailable` | 检查驱动/容器 GPU 挂载；GRPO 必须有可用 GPU |
| 模型下载失败/超时 | 配置 `HF_ENDPOINT` 镜像或 `HF_TOKEN`，也可先手动下载模型到本地路径 |
| 端口冲突（5700/8000） | 通过 `SHOPSIM_BASE_URL`、`LLM_PORT` 修改端口 |
| 训练时显存不足 | 检查是否已停止模型服务；SFT 需约 48 GB 起、GRPO 建议 96 GB |
| 评估结果 `not_judged` 偏多 | 多为基础设施失败（服务不稳定、超时），检查 ShopSimulator 与 vLLM 日志后重跑 |

---

## 8. 附：一次完整实验的最小命令序列

```bash
# 1. 安装
bash scripts/setup.sh

# 2. 终端 A：启动 ShopSimulator（保持运行）
bash scripts/start_environment.sh

# 3. 终端 B：启动基座模型（评估/训练前需切换）
bash scripts/serve_model.sh Qwen/Qwen3.5-2B

# 4. 终端 C：Baseline 评估
bash scripts/baseline.sh

# 5. 停止模型服务 → SFT 训练
bash scripts/sft.sh

# 6. 评估 SFT
bash scripts/serve_model.sh outputs/models/sft-merged
bash scripts/evaluate.sh sft

# 7. 停止模型服务 → GRPO 训练（先 dry-run）
bash scripts/grpo.sh --dry-run
bash scripts/grpo.sh

# 8. 导出并评估 GRPO checkpoint
bash scripts/export_grpo.sh outputs/models/grpo/global_step_100/actor outputs/models/grpo-merged
bash scripts/serve_model.sh outputs/models/grpo-merged
bash scripts/evaluate.sh grpo
```

详细设计与公式见：

- [数据采集](docs/data-collection.md)
- [LoRA SFT](docs/sft.md)
- [GRPO with veRL](docs/grpo.md)
- [留出集评估](docs/evaluation.md)
- [Reward v3 设计](docs/reward-v3.md)
