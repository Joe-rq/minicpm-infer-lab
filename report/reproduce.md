# 参赛作品复现说明

> 公开版说明：本仓只带补丁，不带完整的插件源码树，也不带模型与数据集。下文的 `vllm-plugin-FL/` 目录，请先克隆上游 `flagos-ai/vllm-plugin-FL` 的指定提交，再按 [patches/README.md](../patches/README.md) 应用补丁得到。文中的 `report.md` 即[技术报告](report.md)。

## 1. 作品内容与成果

本作品包含两项按平台分别验证的 attention 优化，补丁见 [patches/](../patches/README.md)：

- **沐曦 C500：prefill 注意力主机侧重复构造消除**——将累积序列长度从每层 forward 构造提升到每步 metadata build 构造一次，消除逐层重复的 GPU→CPU 同步、H2D 传输与累加内核启动。改动 `vllm_fl/dispatch/backends/vendor/metax/impl/attention/flash_attn.py`（4 hunk，+13/−6 行）。
- **天数 BI-V150：prefill Q 分块**——在插件内 fork vLLM 的 `unified_attention` host 函数，仅当 `max_seqlen_q > 1` 时把 `BLOCK_Q` 从 2 提到 16（`BLOCK_M` 随之为 128）；decode 路径逐字不变。新增 `vllm_fl/attention/triton_unified_attention_fl.py`、`vllm_fl/attention/triton_attn_fl.py`，并在 `flaggems.py` / `iluvatar.py` 各加 env 门控（`VLLM_FL_TRITON_ATTN_BLOCK_Q=16`）。不涉及 FlagGems。

```text
工作目录/
└── vllm-plugin-FL/     # 完整源码：上游 flagos-2026-s2 @ 13eb9be69ecc5b5ca4f79c44e9ee40081eaa1bf0 + 本作品两项优化（克隆上游后应用 patches/ 得到）
```

各源原始评测产物（六臂 CSV、serve/bench/eval 日志、evalscope 报告：exp025 整包 sha256 `cb046033e388fb0a4c30beec765c200faec05d37e152d30e95b78b2396b9fbdc`；天数 10-22 证据归档 sha256 `6dc763ac18fb6bf94a6912398afbc5313307bc217560b41473e543e7f806079e`；10-23 证据归档 sha256 `0a8ff562250874dde52a2888a744b4b06d227dd3d4c225f81ab43598e616959a`；10-21 首窗散件清单见 exp035 `SHA256SUMS`）**未随本仓分发**，可应要求提供；归档 sha256 见上。

自测验收结论（沐曦 C500 64GB，A/B 各 3 臂交错配对）：16K total tokens/s **+5.95%**（95% CI [+5.40%, +6.51%]）、16K Mean TTFT **下降 9.35%**、4K Mean TTFT **下降 17.86%** 统计证实（TTFT 为相对基线的绝对值下降，1 − B/A；原口径 A/B−1 为 +10.31% / +21.74%）；4K 吞吐 +3.13%（CI 跨 0）未证实；精度六测全过（六测 = 六臂 1A–6B 各一次精度评测；正确数 102–103/105、零失败请求，见 report.md §5.1.2）。详见 report.md §5.3（计分口径对照）。

天数 BI-V150 同窗配对（官方场景参数）：16K total tokens/s **三窗均值 +46.4%**（基线 897.03 → fork 1313.11；逐窗 +45.6% / +45.2% / +48.4%）、4K **四轮均值（跨三窗）+8.33%**（1730.52 → 1874.61；逐轮 +12.4% / +5.0% / +8.7% / +7.35%；10-21 两轮同窗 + 10-22 + 10-23）；Mean TTFT 16K 下降 34~35%、4K 下降 21~30%（逐轮；百分比为相对基线的下降幅度）；精度 **97.14%**（正确 102/105、请求 105/105、0 errored；基线 1 次 97.14%、fork 三轮 96.19%/97.14%/97.14%，范围 [96.19%, 97.14%]）。两平台数据分别报告，详见 report.md §5.1–5.2/§7。

**交付源码哈希（前 8 位；完整值可由包内文件重算）**：

| 文件 | sha256 前 8 |
|---|---|
| `vllm_fl/dispatch/backends/vendor/metax/impl/attention/flash_attn.py`（METAX） | `e952822f` |
| `vllm_fl/attention/triton_unified_attention_fl.py`（天数 fork） | `bf02d388` |
| `vllm_fl/attention/triton_attn_fl.py`（天数 shim） | `7e37691e` |
| `vllm_fl/dispatch/backends/flaggems/flaggems.py`（天数门控） | `3e2cb5c8` |
| `vllm_fl/dispatch/backends/vendor/iluvatar/iluvatar.py`（天数门控） | `24fb0f9f` |

前 8 位仅供快速人工比对；完整值以对包内对应文件执行 `sha256sum` 重算为准（下同）。

## 2. 环境

| 项 | 值 |
|---|---|
| 硬件 | 沐曦曦云 C500（64 GB） |
| 系统 / 运行时 | 平台预装镜像（FlagOS → vllm:0.24.0 → Python 3.12 → maca 3.7.0.38 系） |
| vLLM | `0.24.0+empty`（基础版本 0.24.0） |
| torch | `2.8.0+metax3.7.0.7` |
| Triton | `3.0.0+metax3.7.0.7` |
| evalscope | `1.11.1` |
| FlagGems | tag `v5.3.5` @ `a7620cc191a0b42e040194622c5758b22a7a25dc`（未修改，比赛指定版） |
| 天数硬件 | BI-V150 ×1（32 GiB，driver 4.5.0，IX-ML 4.4.0） |
| 天数软件 | vLLM 0.24.0 + vllm-plugin-FL + FlagGems；编译缓存键 `f7af72be36` |
| 天数 serve | 官方参数 + `VLLM_FL_TRITON_ATTN_BLOCK_Q=16`（仅 fork 臂）；`FULL_DECODE_ONLY`；端口 9031 |

验收实测环境：实例系统盘重建后按冻结版本指纹逐项重装（torch/vllm/triton/plugin/FlagGems 版本一致；Kernel driver 3.8.30 为平台侧宿主驱动）。

## 3. 模型与数据准备

1. **模型**：MiniCPM5-2B（ModelScope `OpenBMB/MiniCPM5-2B`），放置于 `/workspace/MiniCPM5-2B`（11 个文件；验收时为 ModelScope 直拉）。**模型不随作品包分发**，按比赛官方途径准备。
2. **算子库**：FlagGems tag `v5.3.5` clone 至 `/workspace/FlagGems`（本作品未修改）。
3. **精度数据集**：math_500（Level 3，105 题；evalscope 官方数据集，需自行准备）置于 `/workspace/evalscope-datasets/math_500`；验收用 `test.jsonl` sha256 `35dc41080a36…6132`（前 16 位 + 末 4 位，仅快速比对；完整值以 `sha256sum` 重算为准）。**数据集不随作品包分发**。
4. **插件**：`vllm-plugin-FL/` 为比赛指定 branch 加本作品补丁的完整源码（克隆上游指定提交后应用 `patches/` 得到），放置于 `/workspace/vllm-plugin-FL`。

## 4. 安装

平台预装镜像已含 vLLM/torch/MACA 运行时。插件安装（在 `/workspace/vllm-plugin-FL` 目录）：

```bash
pip install --no-build-isolation .
```

> 比赛原文的安装指令仅此句、未含安装目标；上式为按目录安装的最小完整形式。实际加载验证方式见 §5 末「实际加载路径核验」。

## 5. 启动与性能评测（官方命令）

> 顺序提示：先完成本节末尾的「实际加载路径核验」（确认 site-packages 侧为本包补丁态）再启动 serve——运行中的进程不会因事后覆盖文件而改变已加载模块；切换补丁/原版同样须先停 serve、同步文件、再启动。

**启动 serve**（官方参数，须与基线一致）：

```bash
export VLLM_PLUGINS=fl
cd /workspace
vllm serve /workspace/MiniCPM5-2B --port 9031 --served-model-name minicpm \
  --gpu-memory-utilization 0.85 --max-model-len 131072
```

**双场景性能评测**（官方原文命令）：

```bash
python3 /workspace/vllm-plugin-FL/benchmarks/benchmark_throughput_serve.py \
  --model /workspace/MiniCPM5-2B \
  --served-model-name minicpm \
  --port 9031 \
  --test-cases '[[4096,1024,64,256],[16384,1024,64,128]]'
```

验收实跑在上述命令上另置 `MACA_PATH=/opt/maca`、`PATH` 前缀 `/opt/conda/bin`、解释器 `/opt/conda/bin/python3.12 -u`；wrapper 配置 `RUNS=4`、`SKIP_FIRST=1`（bench 日志头部回显；若环境未预置可 `export RUNS=4 SKIP_FIRST=1`）。输出为 `benchmark_results/` 下 `raw_runs_*.csv`（两场景写同一文件，9 行 = header + 2 场景 × 4 runs）与 `summary_*.csv`。评分口径字段为 `Total tok/s`。

**实际加载路径核验**（验收实测发现，复现必查）：本环境运行时从 site-packages 加载 `vllm_fl`，**不是**直接读 `/workspace/vllm-plugin-FL` 工作区。改动工作区文件后必须同步拷贝并清缓存，否则改动不生效：

```bash
F=vllm_fl/dispatch/backends/vendor/metax/impl/attention/flash_attn.py
cp "/workspace/vllm-plugin-FL/${F}" "/opt/conda/lib/python3.12/site-packages/${F}"
find /opt/conda/lib/python3.12/site-packages/vllm_fl -name __pycache__ -type d -exec rm -rf {} +
# 生效核验：sha256sum 两侧一致；A=原版 f81fa552…，B=补丁 e952822f…（本包交付态为 B）
```

### 天数 BI-V150 启动与评测

```bash
# fork 臂
export VLLM_PLUGINS=fl
export VLLM_FL_TRITON_ATTN_BLOCK_Q=16
cd /workspace
vllm serve /workspace/MiniCPM5-2B --port 9031 \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --served-model-name minicpm --gpu-memory-utilization 0.85 \
  --max-model-len 131072
```

```bash
# 基线臂（唯一差异：不设 VLLM_FL_TRITON_ATTN_BLOCK_Q，其余逐字相同；切换前先停 serve）
unset VLLM_FL_TRITON_ATTN_BLOCK_Q
export VLLM_PLUGINS=fl
cd /workspace
vllm serve /workspace/MiniCPM5-2B --port 9031 \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --served-model-name minicpm --gpu-memory-utilization 0.85 \
  --max-model-len 131072
```

两臂使用同一份交付树：fork 文件始终在位（含 site-packages 侧），未设 env 时门控不激活、走原生 `TRITON_ATTN`，故两臂唯一差异是该 env 有无。

评测使用 vLLM 自带 `vllm bench serve`，场景参数与官方一致：

```bash
# 16K（128 prompts / concurrency 64）
vllm bench serve --backend vllm --host localhost --port 9031 --model minicpm \
  --tokenizer /workspace/MiniCPM5-2B --endpoint /v1/completions \
  --dataset-name random --random-input-len 16384 --random-output-len 1024 \
  --num-prompts 128 --max-concurrency 64 --ignore-eos --seed 0

# 4K（256 prompts / concurrency 64）
vllm bench serve --backend vllm --host localhost --port 9031 --model minicpm \
  --tokenizer /workspace/MiniCPM5-2B --endpoint /v1/completions \
  --dataset-name random --random-input-len 4096 --random-output-len 1024 \
  --num-prompts 256 --max-concurrency 64 --ignore-eos --seed 0
```

**实际加载路径核验**：与沐曦同理，运行时从 site-packages 加载 `vllm_fl`。把本包 `vllm_fl/attention/triton_unified_attention_fl.py`、`triton_attn_fl.py`，以及 `vllm_fl/dispatch/backends/flaggems/flaggems.py`、`vllm_fl/dispatch/backends/vendor/iluvatar/iluvatar.py` 真拷贝到 site-packages 对应目录，清 `__pycache__`，核验四个文件 sha256 前缀 `bf02d388…` / `7e37691e…` / `3e2cb5c8…` / `24fb0f9f…`（前 8 位见 §1 哈希表；完整值可由包内文件重算）；并核验后两者含 `VLLM_FL_TRITON_ATTN_BLOCK_Q` 门控；未同步则 fork 不生效。

**配对与预热（复现同窗条件）**：

- 两臂使用同一 TunedConfig 缓存初态：基线臂前对 `/root/.flaggems/config_cache/TunedConfig_*.db` 做快照（复制到独立目录并生成 sha256 清单）；每臂停止 serve 后按快照恢复、逐字节核验一致，再启动下一臂。
- 每个场景正式测量前先跑 1 条单请求、输出 1 token 的预热（在上面的 `vllm bench serve` 命令中加 `--num-prompts 1 --random-output-len 1 --max-concurrency 1`），预热不计入结果。

身份门：fork serve 日志出现 `Using FL TritonAttentionBackend fork (BLOCK_Q=16)`；基线臂不设 env 时日志为 `Op 'attention_backend' using 'default.flagos'`。

## 6. 精度评测（官方命令）

```bash
evalscope eval \
  --model minicpm \
  --api-url "http://127.0.0.1:9031/v1/chat/completions" \
  --api-key EMPTY \
  --eval-type openai_api \
  --datasets math_500 \
  --dataset-args '{"math_500": {"dataset_id": "/workspace/evalscope-datasets/math_500", "subset_list": ["Level 3"]}}' \
  --eval-batch-size 8 \
  --timeout 3600 \
  --generation-config '{"temperature": 1.0, "top_p": 0.95, "max_tokens": 32768}' \
  --ignore-errors
```

> `--ignore-errors` 为官方原命令参数：它会将失败样本从分母剔除，故复现时**必须**另查报告内 `execution_summary`（succeeded/errored）——errored≠0 即分母漂移，该次结果不能计入达标判断，应排查原因后重跑；沐曦验收六次均为 105/105 全成、errored=0，分母无漂移，accuracy 与基线可直接比较。**天数侧命令分两组**：exp022 基线（10-13）与 fork 10-21 轮与上式同参（含 `--timeout 3600`、`max_tokens 32768`）；fork 10-22/10-23 轮仅设 `temperature 1.0` + `top_p 0.95`，未设 `--timeout` 与 `max_tokens`（取服务端默认）；其余数据集/批量/`--ignore-errors` 相同。四次自测（基线 97.14%、fork 96.19%/97.14%/97.14%）均在天数平台执行，不构成上式沐曦官方命令的复现结果。

## 7. 结果校验

- **性能**：`summary_*.csv` 的 4K/16K 行 `Total tok/s` 与 `Mean TTFT (ms)`；对照 report.md §5.1 逐臂表（验收区间：4K 4947.98–5327.88、16K 6966.78–7427.69 tok/s）。不同时间/实例的绝对值可能不同（本验收未做跨日重复测量）；A/B 配对相对效应为主要结论。
- **精度**：`reports/minicpm/math_500.json` 的 `metrics[0]`（accuracy）与 `execution_summary`（succeeded=105、errored=0）；验收正确数 102–103/105，达标线 ≥100。
- **补丁生效**：以 §5 末的 site-packages sha256 核验为准（`flash_attn.py` = `e952822f…`，交付态即 B）；serve 日志中 attention 路径仍走 `default.flagos` dispatch——本补丁不改 dispatch 选择，**勿以日志变化判断生效与否**；诊断侧特征（可选）：16K 混合负载步级 profiler 中 `reduce_then_scan` 内核次数 42/步 → 2/步。
- **天数**：`vllm bench serve` 输出的 Total token throughput；窗均值 16K 897.03 → 1313.11（三窗）、4K 1730.52 → 1874.61（四轮，跨三窗）；精度报告 `execution_summary` 105/105、errored=0，accuracy 0.9714（fork 10-22/10-23 两轮复现；10-21 为 0.9619）。

## 8. 恢复方式

本包交付树不含 `.git`，恢复原版不使用版本控制回退，两条路径任选：

1. **官方仓库重取**（推荐）：从 https://github.com/flagos-ai/vllm-plugin-FL 取比赛指定 branch `flagos-2026-s2` 的基线 commit `13eb9be69ecc5b5ca4f79c44e9ee40081eaa1bf0`（见 §1）下 `vllm_fl/dispatch/backends/vendor/metax/impl/attention/flash_attn.py` 覆盖本地；
2. **反向补丁**：本作品补丁仅 4 个 hunk（改动说明见 report.md §3.1.2）；正向 diff 见 `patches/metax-attn-host-hoist.patch`，恢复请优先用路径 1。
3. **天数 fork 回退**：不设 `VLLM_FL_TRITON_ATTN_BLOCK_Q` 即走原生 `TRITON_ATTN`（shim 惰性，不加载 fork），无需删除 fork 文件；METAX 基线仍需按上两条恢复 `flash_attn.py`。

恢复后**必须**停 serve → 按 §5 末同步 site-packages → 核验 `flash_attn.py` sha256 前 8 位回到 `f81fa552` → 重启 serve。

## 9. 天数 BI-V150 核验摘要

天数 fork 臂身份门为 serve 日志 `Using FL TritonAttentionBackend fork (BLOCK_Q=16)`；基线臂不设 env 时走原生 `TRITON_ATTN`（日志 `Op 'attention_backend' using 'default.flagos'`）。同窗配对：16K **三窗均值 +46.4%**（逐轮 +45.6% / +45.2% / +48.4%）、4K **四轮均值（跨三窗）+8.33%**（逐轮 +12.4% / +5.0% / +8.7% / +7.35%；10-21 两轮同窗）；精度 **97.14%**（正确 102/105、请求 105/105、0 errored；基线 1 次 97.14%、fork 三轮 96.19%/97.14%/97.14%）。两臂切换均做 TunedConfig 缓存 restore+verify；各轮所属窗初态不同（10-21 两轮同窗），只作同窗配对与均值；不跨窗比较绝对值。
