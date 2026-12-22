# MiniCPM Inference Lab

在两款国产加速卡上定位并消除 MiniCPM5-2B 推理的两处 attention 瓶颈。16K 输入场景下，同条件配对自测的总吞吐变化是：沐曦 C500 +5.95%，天数 BI-V150 +46.4%。

这是 FlagOS 开放计算全球挑战赛 S2 赛道二的参赛技术工作。我是主要贡献者；实验设计、代码和文档由 AI 代理在我的目标、预算和验收标准下完成。本仓是面向公开阅读的整理版，只收录技术内容，吞吐数字都能用一条命令重算。

[English](#english)

## 一分钟看完

| 平台 | 改了什么 | 4K 输入 | 16K 输入 |
|---|---|---|---|
| 沐曦 C500 | 每层重复做的序列长度准备，改成每步做一次 | 吞吐 +3.13%，未达统计证实（-6.19% 至 +13.38%）；首 token 延迟下降 17.86% | 吞吐 +5.95%（+5.40% 至 +6.51%）；首 token 延迟下降 9.35% |
| 天数 BI-V150 | prefill 注意力的 Q 分块从 2 调到 16 | 吞吐 +8.33% | 吞吐 +46.4% |

吞吐指 total tokens/s，括号里是 95% 置信区间，分母都是同条件下的原版。两块卡的改动不同，统计方法也不同，不能横向比较。精度方面，沐曦六次评测每次答对 102 到 103 题（共 105 题），天数补丁三次为 96.19% 到 97.14%，都没有失败请求。

以上是团队自测，不是组委会复测。组委会的结果单独列在[官方成绩](#官方成绩)。

## 两处改动

**沐曦 C500：每层重复的准备，改成每步一次。** 原版的 prefill 注意力在每一层 forward 里都把序列长度从 GPU 拷回 CPU，再在 GPU 上重建累积长度，而同一步里 42 层用的是同一份数据。补丁把这一步提到每步构建元数据的时候做一次，各层直接复用。改动只涉及一个文件，4 处，+13 −6 行。同条件的诊断窗口里，注意力主机链的空闲占比从 12.08% 降到 1.83%，步周期从 207.6 ms 降到 184.1 ms。

**天数 BI-V150：prefill 的 Q 分块从 2 调到 16。** vLLM 0.24.0 的 Triton attention 在 prefill 时，每个程序只处理 2 行查询，同一批 KV 数据被反复读取。把 `BLOCK_Q` 调到 16 以后，单个程序处理的查询行数变多，KV 读取按行共享，16K 单请求单层的程序数从 16,386 降到 2,050。改动是插件里的一份 host 函数副本，加一个环境变量开关；不设开关就走原生路径，decode 路径不变。内核级对照 12/12 逐位一致；分块取 8 或 16 时，微基准快 2.24 到 2.58 倍。

补丁和用法见 [patches/](patches/README.md)。每处改动的机制、证据和适用边界在[技术报告](report/report.md)第 3 节。

## 数字是怎么测出来的

- **沐曦**：原版与补丁按 A,B、B,A、A,B 的顺序交错跑 6 臂，组成 3 对。每臂是一次完整的官方评测流程，取第 2 到第 4 次运行的均值。吞吐取每对的对数比，报几何均值；置信区间是自由度为 2 的配对 t 区间。区间跨过 0 就写「未达统计证实」，4K 吞吐属于这种情况。
- **天数**：同一个时间窗口里先跑原版、再跑补丁。16K 做了 3 个窗口（+45.6% / +45.2% / +48.4%），4K 做了 4 轮（+12.39% / +5.00% / +8.69% / +7.35%）。每次切换前把算子调优缓存恢复到同一份快照，并逐字节核对。报的是均值之比：16K 从 897.03 到 1313.11 token/s。
- **精度**：math_500 Level 3，共 105 题。原版和补丁各测多次，每次都记录答对题数和失败请求数。

## 一条命令复核

```sh
python3 verify/reproduce.py
```

只需要 Python 3.9 或更新版本，不需要 GPU、网络或第三方包。脚本从 [verify/throughput.csv](verify/throughput.csv) 的 13 组配对值重算上表的四个吞吐数字和置信区间，输出保留两位小数。这能复核统计，代替不了在硬件上重跑。

## 仓库内容

| 路径 | 内容 |
|---|---|
| [report/report.md](report/report.md) | 技术报告，即参赛提交版的正文 |
| [report/reproduce.md](report/reproduce.md) | 复现步骤：环境、启动与评测命令、结果校验 |
| [report/figures/](report/figures/)、[report/data/](report/data/) | 报告里的图，以及画图所用的数据 |
| [report/official-result.json](report/official-result.json) | 组委会公布的最终成绩 |
| [patches/](patches/README.md) | 两处改动的补丁和两个新增源文件 |
| [verify/reproduce.py](verify/reproduce.py) | 吞吐数字的复核脚本与配对数据 |
| [LICENSE](LICENSE)、[NOTICE](NOTICE) | Apache-2.0；补丁派生自上游代码，版权声明保留 |

本仓不带完整的插件源码树、模型权重、评测数据集和原始运行日志。原始证据的归档哈希写在复现说明里，需要时可以联系我。

## 官方成绩

参赛队名 byxjxz。组委会公布的最终成绩是总分 63.05，在 146 支队伍里排第 96 名，奖项为「无」。

| 分项 | 得分 | 组委会的依据 |
|---|---|---|
| 天数 | 39.753 | 复测 +56.79% |
| 沐曦 | 3.185 | 按报告值计分：4K +3.15%、16K +5.95%，均值 +4.55%；复测均值 +4.56% |
| 创新 | 20.12 | 专家评分 |

全部队伍的总分中位数是 107.575，本队低于中位数。按各分项排序，天数第 93 名，沐曦第 79 名，创新第 25 名。差距在绝对吞吐：赛后对照前两名队伍的技术分享做了复盘，差距主要在没有采用低比特量化、低比特 KV 这类幅度更大的手段，而不在测量或报告上。

数据取自官方榜单接口，2026-12-03 发布，整理在 [report/official-result.json](report/official-result.json)。

## 局限

- 样本小：沐曦每档 3 对，天数 16K 是 3 个窗口。换一台机器，绝对值会不同；结论只对同条件配对成立。
- 天数的 Q 分块只改了一个常量，再往上调的边界没有测。
- 补丁只在 vLLM 0.24.0 和 vllm-plugin-FL 的指定提交上验证过，换版本需要重新验证。
- 天数补丁的三次精度评测里，有两次的评测命令没有设 `--timeout` 和 `max_tokens`，取的是服务端默认值，详见技术报告第 7 节。

## English

**MiniCPM Inference Lab** holds two attention-path optimizations for MiniCPM5-2B serving, each found and validated on a different Chinese accelerator. The work was done for the FlagOS Open Computing Global Challenge S2, Track 2. I was the main contributor; AI agents did the implementation under my goals, budgets and acceptance criteria.

- **MetaX C500.** The prefill attention rebuilt the same cumulative sequence lengths in every layer. The patch builds them once per step and reuses them in all 42 layers. 16K total tokens/s: +5.95% (95% CI +5.40% to +6.51%), from three interleaved pairs.
- **Iluvatar BI-V150.** The prefill Q tile covered only 2 query rows per program, so KV tiles were read repeatedly. Raising `BLOCK_Q` to 16 shares those reads across rows. The decode path is untouched. 16K total tokens/s: +46.4% over three paired windows.

The organizers' re-test gave +56.79% on BI-V150 and +4.56% on average on C500. The full record, including the final rank (96 of 146) and what was not confirmed, is in the tables above.

Start with the [technical report](report/report.md). Patches are in [patches/](patches/README.md), and `python3 verify/reproduce.py` recomputes the headline numbers from the paired data. License: Apache-2.0.
