#!/usr/bin/env python3
"""重算 README 里的四个吞吐数字。

读取与本文件同目录的 throughput.csv：13 行配对值，每行是一个平台、一个输入档下的
原版与优化后总吞吐（token/s）。只需要 Python 3.9 或更新版本，不需要 GPU、网络或
第三方包。

口径
    C500      三对交错实验：每对取「优化 / 原版」的自然对数，取均值后还原为几何均值
              增幅；区间是对数域的双侧 95% t 区间（自由度 2）。
    BI-V150   「候选均值 / 基线均值 − 1」；16K 是三个窗口各一对，4K 是四个窗口共四对。

两个平台的方法不同，输出不要横向相减。本脚本只能复核统计，代替不了在硬件上重跑，
也不涉及数值正确性。

用法
    python3 reproduce.py
退出码 0 = 重算成功；1 = 数据不完整、重复或非法。
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path
from statistics import mean, stdev

# 每个平台、每个输入档应有的配对数。缺一对即视为数据不完整，不做部分重算。
EXPECTED = {("C500", "4k"): 3, ("C500", "16k"): 3,
            ("BI-V150", "4k"): 4, ("BI-V150", "16k"): 3}
COLUMNS = ["platform", "context", "pair", "baseline_tokens_s", "candidate_tokens_s"]
# 自由度为 2 的双侧 95% t 分位数。
T975_DF2 = 4.302652729911275


def load(path: Path) -> dict[tuple[str, str], list[tuple[float, float]]]:
    groups: dict[tuple[str, str], dict[int, tuple[float, float]]] = {key: {} for key in EXPECTED}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != COLUMNS:
            raise ValueError(f"表头应为 {COLUMNS}，实际是 {reader.fieldnames}")
        for row in reader:
            key = (row["platform"], row["context"])
            if key not in EXPECTED:
                raise ValueError(f"未知的平台或输入档：{key}")
            try:
                index = int(row["pair"])
                base = float(row["baseline_tokens_s"])
                candidate = float(row["candidate_tokens_s"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"解析不了的一行：{row}") from exc
            if index in groups[key] or not all(math.isfinite(x) and x > 0 for x in (base, candidate)):
                raise ValueError(f"重复或非法的配对：{key} 第 {index} 对")
            groups[key][index] = (base, candidate)
    ordered: dict[tuple[str, str], list[tuple[float, float]]] = {}
    for key, pairs in groups.items():
        if set(pairs) != set(range(1, EXPECTED[key] + 1)):
            raise ValueError(f"配对不完整：{key} 应有 {EXPECTED[key]} 对，实际是第 {sorted(pairs)} 对")
        ordered[key] = [pairs[i] for i in range(1, EXPECTED[key] + 1)]
    return ordered


def compute(groups: dict[tuple[str, str], list[tuple[float, float]]]):
    """逐组产出 (平台, 输入档, (增幅[, 区间下界, 区间上界]))，单位都是百分比。"""
    for (platform, context), pairs in groups.items():
        if platform == "C500":
            diffs = [math.log(candidate / base) for base, candidate in pairs]
            center = mean(diffs)
            radius = T975_DF2 * stdev(diffs) / math.sqrt(len(diffs))
            yield platform, context, tuple(100 * math.expm1(x) for x in (center, center - radius, center + radius))
        else:
            yield platform, context, (100 * (mean(c for _, c in pairs) / mean(b for b, _ in pairs) - 1),)


def main() -> int:
    try:
        groups = load(Path(__file__).with_name("throughput.csv"))
    except (OSError, ValueError) as exc:
        print(f"reproduce: 数据有问题，不重算：{exc}", file=sys.stderr)
        return 1
    for platform, context, stats in compute(groups):
        interval = f"  95% CI [{stats[1]:+.2f}%, {stats[2]:+.2f}%]" if len(stats) == 3 else ""
        print(f"{platform:8} {context:4} {stats[0]:+.2f}%{interval}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
