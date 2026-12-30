#!/usr/bin/env python3
"""只读复核 graph-scalar / graph-batch 正反两个顺序的正式测量包。"""

import argparse
import json
from pathlib import Path
import sys

from dev13_summary import check_sources, point_limit, read_arm


CONCURRENCIES = (1, 2, 4, 8)


def compare_point(scalar, batch):
    result = {"scalar_tok_s": scalar["tok_s_median"], "batch_tok_s": batch["tok_s_median"]}
    limit = point_limit(scalar, batch)
    if limit:
        return {**result, "limit": limit}
    change = 100 * (result["batch_tok_s"] / result["scalar_tok_s"] - 1)
    noise = max(p["metrics"]["output_tokens_per_second"]["relative_range_pct"] for p in (scalar, batch))
    return {**result, "change_pct": change, "repeat_range_pct": noise}


def audit_pair(ab, ba):
    a, b = "graph-scalar", "graph-batch"
    arms = [read_arm(root / name, formal=True) for root, name in ((ab, a), (ab, b), (ba, b), (ba, a))]
    for arm in arms:
        if set(arm["points"]) != set(CONCURRENCIES) or any(
            set(p["rates"]) != {1, 2, 3} for p in arm["points"].values()
        ):
            raise ValueError("需要 c1/2/4/8 各三次重复，编号为 1、2、3")
    identity, starts = check_sources(arms)
    if identity["run"]["config.requests"] != 64 or identity["build"]["profile"] != "release":
        raise ValueError("需要 release 构建和每次 64 个测量请求")
    if any(t >= u for t, u in zip(starts, starts[1:])):
        raise ValueError("启动时间不符合先 AB 后 BA 的独立采集顺序")

    points, limits = [], []
    for conc in CONCURRENCIES:
        sa, sb, rb, ra = [arm["points"][conc] for arm in arms]
        forward, reverse = compare_point(sa, sb), compare_point(ra, rb)
        pair = (forward, reverse)
        if any("limit" in p for p in pair):
            limits.append(f"c{conc} 有失败、缺测或未收敛点")
        elif conc == 1:
            if any(abs(p["change_pct"]) > p["repeat_range_pct"] for p in pair):
                limits.append("c1 对照超出重复波动，先做同配置 A/A")
        elif any(abs(p["change_pct"]) <= p["repeat_range_pct"] for p in pair):
            limits.append(f"c{conc} 变化未超过重复波动")
        elif forward["change_pct"] * reverse["change_pct"] < 0:
            limits.append(f"c{conc} 两轮变化方向相反")
        points.append({"concurrency": conc, "ab": forward, "ba": reverse})
    return {"status": "hold" if limits else "comparable", "limitations": limits, "points": points}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ab", type=Path, help="先 scalar 后 batch 的结果根")
    parser.add_argument("ba", type=Path, help="先 batch 后 scalar 的结果根")
    args = parser.parse_args(argv)
    try:
        report = audit_pair(args.ab, args.ba)
    except (OSError, ValueError) as exc:
        print(f"DEV-13 配对校验失败，{exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
