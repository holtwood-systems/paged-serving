#!/usr/bin/env python3
"""DEV-13/14 serving A/B 结果根汇总工具。

读取结果根下各臂（含 server.log 的子目录）的 run summary/metadata，
生成 ab_summary.csv 并打印 Markdown 对比表与关键臂比值。
只汇总已落盘事实，不做超出测量范围的声明。

用法: python3 dev13_summary.py results/<date>-<gpu>-dev13"""
import csv
import json
import sys
from pathlib import Path

ARMS_ORDER = ["graph-scalar", "graph-batch", "eager-scalar", "eager-batch"]
CONC = [1, 2, 4, 8]

def main(root):
    root = Path(root)
    arms = [d for d in root.iterdir() if d.is_dir() and (d / "server.log").exists()]
    def arm_key(d):
        return ARMS_ORDER.index(d.name) if d.name in ARMS_ORDER else len(ARMS_ORDER)
    rows = []
    envs = {}
    for arm in sorted(arms, key=arm_key):
        for conc in CONC:
            runs = sorted(arm.glob(f"paged-serving_closed_c{conc}_work_r*"))
            if not runs:
                continue
            recs = []
            for run in runs:
                s = json.loads((run / "summary.json").read_text())
                meta = json.loads((run / "run_metadata.json").read_text())
                env = meta.get("environment", {})
                key = json.dumps(env, sort_keys=True)
                envs.setdefault(arm.name, key)
                errs = s.get("errors", {}) or {}
                recs.append({
                    "repeat": meta["load"]["repeat"],
                    "tok_s": s["throughput"]["output_tokens_per_second"],
                    "req_s": s["throughput"]["successful_requests_per_second"],
                    "tpot_p50": s["tpot_ms"]["p50"] if s.get("tpot_ms") else None,
                    "tpot_p95": s["tpot_ms"]["p95"] if s.get("tpot_ms") else None,
                    "ttft_p95": s["ttft_ms"]["p95"] if s.get("ttft_ms") else None,
                    "success": s["requests"]["success_rate_pct"],
                    "err_429": sum(v for k, v in errs.items() if "429" in str(k)),
                    "errors": sum(errs.values()) if errs else 0,
                })
            recs.sort(key=lambda r: r["repeat"])
            med = sorted(r["tok_s"] for r in recs)[len(recs)//2]
            rows.append({
                "arm": arm.name, "conc": conc, "repeats": len(recs),
                "tok_s_values": recs, "tok_s_median": med,
                "tok_s_mean": sum(r["tok_s"] for r in recs)/len(recs),
                "tpot_p50_mean": sum(r["tpot_p50"] for r in recs if r["tpot_p50"])/len(recs),
                "tpot_p95_mean": sum(r["tpot_p95"] for r in recs if r["tpot_p95"])/len(recs),
                "ttft_p95_mean": sum(r["ttft_p95"] for r in recs if r["ttft_p95"])/len(recs),
                "success_min": min(r["success"] for r in recs),
                "err_429_total": sum(r["err_429"] for r in recs),
                "errors_total": sum(r["errors"] for r in recs),
            })
    # CSV
    with open(root / "ab_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm","concurrency","repeats","tok_s_r1","tok_s_r2","tok_s_r3",
                    "tok_s_median","tok_s_mean","tpot_p50_ms","tpot_p95_ms","ttft_p95_ms",
                    "success_min_pct","err_429_total","errors_total"])
        for r in rows:
            vals = [round(x["tok_s"],3) for x in r["tok_s_values"]]
            vals += [""]*(3-len(vals))
            w.writerow([r["arm"], r["conc"], r["repeats"], *vals,
                        round(r["tok_s_median"],3), round(r["tok_s_mean"],3),
                        round(r["tpot_p50_mean"],3), round(r["tpot_p95_mean"],3),
                        round(r["ttft_p95_mean"],3), r["success_min"],
                        r["err_429_total"], r["errors_total"]])
    # Markdown
    print("| arm | c | tok/s（r1/r2/r3） | tok/s median | TPOT p50 ms | TPOT p95 ms | TTFT p95 ms | 成功率 min |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        vals = "/".join(f"{x['tok_s']:.1f}" for x in r["tok_s_values"])
        print(f"| {r['arm']} | {r['conc']} | {vals} | {r['tok_s_median']:.1f} | "
              f"{r['tpot_p50_mean']:.2f} | {r['tpot_p95_mean']:.2f} | {r['ttft_p95_mean']:.1f} | {r['success_min']:.1f}% |")
    print()
    # 关键比值：graph-batch vs graph-scalar
    print("### graph-batch / graph-scalar 吞吐比值（median tok/s）")
    print()
    print("| c | graph-scalar | graph-batch | 比值 |")
    print("|---|---|---|---|")
    gs = {(r["arm"], r["conc"]): r for r in rows}
    for conc in CONC:
        a = gs.get(("graph-scalar", conc)); b = gs.get(("graph-batch", conc))
        if a and b:
            print(f"| {conc} | {a['tok_s_median']:.1f} | {b['tok_s_median']:.1f} | {b['tok_s_median']/a['tok_s_median']:.3f}x |")
    print()
    print("### 臂环境回写校验")
    for arm, env in sorted(envs.items()):
        print(f"- {arm}: `{env}`")

if __name__ == "__main__":
    main(sys.argv[1])
