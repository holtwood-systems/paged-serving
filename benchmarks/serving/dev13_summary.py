#!/usr/bin/env python3
"""校验 DEV-13/14 的单次 sweep，写出 ab_summary.csv 和描述性对照表。"""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import re
import shlex
import statistics
import sys

import audit_provenance
from plots import aggregate, values_at
from validate_results import audit_package, load_json


ARMS_ORDER = ["graph-scalar", "graph-batch", "eager-scalar", "eager-batch"]
SWITCH = "TLLM_BATCH_DECODE"
GRAPH = "TLLM_FFI_CUDA_GRAPHS"


def summarize(runs, metrics):
    samples = [run["summary"] for run in runs]
    rates = values_at(samples, "throughput", "output_tokens_per_second")
    errors = [sample["errors"] for sample in samples]
    return {
        "rates": {r["repeat"]: r["summary"]["throughput"]["output_tokens_per_second"] for r in runs},
        "tok_s_median": statistics.median(rates) if rates else None,
        "tok_s_mean": aggregate(samples, "throughput", "output_tokens_per_second"),
        "tpot_p50_ms": aggregate(samples, "tpot_ms", "p50"),
        "tpot_p95_ms": aggregate(samples, "tpot_ms", "p95"),
        "ttft_p95_ms": aggregate(samples, "ttft_ms", "p95"),
        "success_min_pct": min(s["requests"]["success_rate_pct"] for s in samples),
        "err_429_total": sum(n for e in errors for k, n in e.items() if "429" in k),
        "errors_total": sum(sum(e.values()) for e in errors),
        "ttft_complete": all(s["ttft_ms"]["samples"] == s["requests"]["success"] for s in samples),
        "metrics": metrics,
    }


def read_arm(arm, formal=False):
    if not (arm / "server.log").is_file():
        raise ValueError(f"{arm.name} 缺少 server.log")
    report, runs, meta = audit_package(arm, formal=formal)
    if report["errors"]:
        issue = report["errors"][0]
        raise ValueError(f"{arm.name} 校验失败，{issue['code']}，{issue['location']}")
    groups = {}
    for run in runs:
        engine, mode, _, dataset = run["group"]
        if (engine, mode, dataset) != ("paged-serving", "closed", "work"):
            raise ValueError(f"{arm.name} 包含非 DEV-13 的负载")
        groups.setdefault(run["group"], []).append(run)
    points = {}
    for group in report["groups"]:
        members = groups[tuple(group["key"])]
        concurrency = members[0]["summary"]["config"]["concurrency"]
        points[concurrency] = summarize(members, group["metrics"])

    # 单臂内逐 run 的一致性已经通过 audit_package。跨臂只允许变化批量开关。
    signature = runs[0]["signature"].copy()
    signature.pop("config.concurrency")
    env = json.loads(signature.pop("environment"))
    identity = {k: meta[k] for k in ("hardware", "software", "commits", "build")}
    identity["run"] = signature
    identity["environment"] = {k: v for k, v in env.items() if k != SWITCH}
    return {"points": points, "identity": identity, "env": env, "path": arm}


def launch_time(arm, command):
    path = arm["path"]
    identity = arm["identity"]
    uuid = identity["hardware"]["gpu_uuid"]
    expected_gpu = f"# gpu_uuid={uuid} cuda_archs={identity['build']['cuda_archs']}"
    with (path / "server.log").open(encoding="utf-8") as log:
        if log.readline().rstrip() != f"# dev13_ab arm={path.name}":
            raise ValueError("启动日志与实验臂不一致")
        try:
            start = datetime.strptime(log.readline().strip(), "# started_utc=%Y-%m-%dT%H:%M:%SZ")
            launch = shlex.split(log.readline())
        except ValueError as exc:
            raise ValueError("启动时间或命令格式不符") from exc
        if expected_gpu not in (line.rstrip() for line in log):
            raise ValueError("日志中的 GPU 或 CUDA 架构不符")
    if launch[:4] != ["#", "launch:", "env", "-i"] or launch[-len(command):] != command:
        raise ValueError("服务启动命令与 provenance 不符")
    assignments = [kv for kv in launch[4:-len(command)]
                   if not kv.startswith(("PATH=", "HOME=", "LD_LIBRARY_PATH="))]
    if sorted(assignments) != sorted(f"{k}={v}" for k, v in arm["env"].items()):
        raise ValueError("启动环境与 run 不符")
    return start


def verified_source(arm):
    path = arm["path"]
    identity = arm["identity"]
    hardware = identity["hardware"]
    commits = identity["commits"]
    expected = {"graph-scalar": "0", "graph-batch": "1"}
    if arm["env"].get(GRAPH) != "1" or arm["env"].get(SWITCH) != expected[path.name]:
        raise ValueError("graph 或 batch 开关与臂名不符")
    max_seqs = "PAGED_SERVING_TINY_LLM_MAX_SEQS"
    allowed = {GRAPH, SWITCH, max_seqs, "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER"}
    if arm["env"].get(max_seqs) != "8" or arm["env"].keys() - allowed:
        raise ValueError("并发上限或额外开关不符合 DEV-13 要求")
    if any(commits.get(key) for key in ("dirty", "paged_serving_dirty", "tiny_llm_dirty")):
        raise ValueError("工作树有未提交修改")
    uuid = hardware.get("gpu_uuid")
    if not isinstance(uuid, str) or not re.fullmatch(r"GPU-[0-9A-Fa-f-]+", uuid):
        raise ValueError("缺少 GPU UUID")
    data = load_json(path / "provenance.json")
    if data.get("server_log") != "server.log" or not audit_provenance.audit_package(path, expect_valid=True)["ok"]:
        raise ValueError("缺少有效 provenance")
    run = identity["run"]
    sections = {
        "engine": {"name": "paged-serving", "commit": commits["paged_serving"]},
        "backend": {"name": "tiny-llm", "commit": commits["tiny_llm"]},
        "model": {k: run["model." + k] for k in ("path", "sha256", "backend_quant")},
        "tokenizer": {"kind": "huggingface", "path": run["model.tokenizer"]},
        "hardware": {k: hardware[k] for k in ("gpu_uuid", "gpu", "driver")},
    }
    for section, fields in sections.items():
        if any(data[section].get(k) != v for k, v in fields.items()):
            raise ValueError(f"来源与运行记录的 {section} 不一致")
    if data.get("environment") != arm["env"] or data.get("build") != {"cuda_archs": identity["build"]["cuda_archs"]}:
        raise ValueError("来源与运行记录的环境或架构不一致")
    command = data["command"]
    for flag, value in (("--model-path", run["model.path"]), ("--tokenizer", run["model.tokenizer"]),
                        ("--backend", "tiny-llm")):
        if command.count(flag) != 1 or audit_provenance.flag_value(command, flag) != value:
            raise ValueError(f"服务命令中的 {flag} 与结果不一致")
    hashes = data.get("inputs_sha256")
    if not isinstance(hashes, dict) or not all(
        isinstance(hashes.get(key), str) and audit_provenance.SHA256_RE.fullmatch(hashes[key])
        for key in ("server", "loadgen", "dataset")
    ):
        raise ValueError("缺少服务程序、loadgen 或数据集哈希")
    source = {**identity, "inputs": hashes, "command": command,
              "tokenizer_sha256": data["tokenizer"]["sha256"], "cuda": data["hardware"]["cuda"]}
    return source, launch_time(arm, command)


def check_sources(arms):
    sources, starts = zip(*(verified_source(arm) for arm in arms))
    first, *others = sources
    if any(other != first for other in others):
        raise ValueError("设备、版本、模型、输入或负载不一致")
    return first, starts


def point_limit(a, b):
    if a["rates"].keys() != b["rates"].keys():
        return "重复编号不一致"
    if a["errors_total"] or b["errors_total"]:
        return "存在请求失败"
    for point in (a, b):
        if point["tok_s_median"] is None:
            return "吞吐缺测"
        if point["tok_s_median"] == 0:
            return "吞吐为零"
        if not point["ttft_complete"]:
            return "成功请求的 TTFT 缺测"
        for key in ("output_tokens_per_second", "ttft_p95_ms"):
            status = point["metrics"][key]["status"]
            if status != "converged":
                return status
    return None


def write_csv(path, arms):
    points = [p for arm in arms.values() for p in arm["points"].values()]
    # r1..r3 保留传统表头。缺失编号留空，额外重复按编号扩列。
    repeats = sorted({1, 2, 3} | {r for p in points for r in p["rates"]})
    fields = ["tok_s_median", "tok_s_mean", "tpot_p50_ms", "tpot_p95_ms", "ttft_p95_ms",
              "success_min_pct", "err_429_total", "errors_total"]
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["arm", "concurrency", "repeats", *(f"tok_s_r{r}" for r in repeats), *fields])
        for name, arm in arms.items():
            for conc, point in sorted(arm["points"].items()):
                values = [point["rates"].get(r) for r in repeats] + [point[key] for key in fields]
                writer.writerow([name, conc, len(point["rates"]),
                                 *(round(v, 3) if v is not None else "" for v in values)])


def display(value):
    return "—" if value is None else f"{value:.2f}"


def print_summary(arms):
    print("| arm | c | tok/s 各次重复 | tok/s 中位数 | TPOT p50 ms | TPOT p95 ms | TTFT p95 ms | 最低成功率 |")
    print("|---|---|---|---|---|---|---|---|")
    for name, arm in arms.items():
        for conc, p in sorted(arm["points"].items()):
            rates = " / ".join(f"r{i}={display(v)}" for i, v in sorted(p["rates"].items()))
            print(f"| {name} | {conc} | {rates} | {display(p['tok_s_median'])} | "
                  f"{display(p['tpot_p50_ms'])} | {display(p['tpot_p95_ms'])} | "
                  f"{display(p['ttft_p95_ms'])} | {p['success_min_pct']:.1f}% |")
    if "graph-scalar" not in arms or "graph-batch" not in arms:
        return
    scalar, batch = arms["graph-scalar"], arms["graph-batch"]
    reason = None
    try:
        check_sources([scalar, batch])
    except ValueError as exc:
        reason = str(exc)
    print("\n### graph-batch / graph-scalar 单次吞吐中位数对照\n")
    print("| c | 比值或限制 |")
    print("|---|---|")
    for conc in sorted(scalar["points"].keys() | batch["points"].keys()):
        a, b = scalar["points"].get(conc), batch["points"].get(conc)
        if a is None or b is None:
            value = "缺少对应并发点"
        else:
            limit = point_limit(a, b) or reason
            value = limit or f"{b['tok_s_median'] / a['tok_s_median']:.3f}x"
        print(f"| {conc} | {value} |")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="包含各臂子目录的结果根")
    root = parser.parse_args(argv).root
    try:
        names = [p.name for p in root.iterdir() if p.is_dir()
                 and (p.name in ARMS_ORDER or (p / "server.log").exists())]
        if not names:
            raise ValueError("没有可汇总的实验臂")
        order = {name: i for i, name in enumerate(ARMS_ORDER)}
        names.sort(key=lambda name: (order.get(name, len(order)), name))
        arms = {name: read_arm(root / name) for name in names}
        print_summary(arms)
        write_csv(root / "ab_summary.csv", arms)
    except (OSError, ValueError) as exc:
        print(f"DEV-13 汇总失败，{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
