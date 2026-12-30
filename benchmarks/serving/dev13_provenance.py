#!/usr/bin/env python3
"""为 DEV-13 serving A/B 单臂结果生成 provenance.json。

只依赖 Python 标准库。GGUF architecture 直接读取文件 metadata；其余模型
几何来自被测 server.log 中 paged-serving 自己打印的配置行，避免在实验
驱动里硬编码某个模型。
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess


GGUF_SCALAR_SIZES = {
    0: 1,   # UINT8
    1: 1,   # INT8
    2: 2,   # UINT16
    3: 2,   # INT16
    4: 4,   # UINT32
    5: 4,   # INT32
    6: 4,   # FLOAT32
    7: 1,   # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}
GGUF_STRING = 8
GGUF_ARRAY = 9
CONFIG_RE = re.compile(
    r"Extracted model config: hidden_dim=(\d+), num_layers=(\d+), "
    r"num_heads=(\d+), num_kv_heads=(\d+), vocab_size=(\d+)"
)
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


def read_exact(handle, size, what):
    data = handle.read(size)
    if len(data) != size:
        raise ValueError(f"GGUF 文件截断：读取 {what} 需要 {size} bytes，实际 {len(data)}")
    return data


def read_u32(handle):
    return struct.unpack("<I", read_exact(handle, 4, "uint32"))[0]


def read_u64(handle):
    return struct.unpack("<Q", read_exact(handle, 8, "uint64"))[0]


def read_gguf_string(handle):
    length = read_u64(handle)
    return read_exact(handle, length, "string").decode("utf-8")


def skip_gguf_value(handle, value_type):
    if value_type == GGUF_STRING:
        read_gguf_string(handle)
        return
    if value_type == GGUF_ARRAY:
        element_type = read_u32(handle)
        count = read_u64(handle)
        if element_type == GGUF_STRING:
            for _ in range(count):
                read_gguf_string(handle)
            return
        if element_type not in GGUF_SCALAR_SIZES:
            raise ValueError(f"GGUF array 含未知元素类型 {element_type}")
        handle.seek(GGUF_SCALAR_SIZES[element_type] * count, 1)
        return
    if value_type not in GGUF_SCALAR_SIZES:
        raise ValueError(f"GGUF metadata 含未知类型 {value_type}")
    handle.seek(GGUF_SCALAR_SIZES[value_type], 1)


def read_gguf_architecture(path):
    """读取 GGUF metadata 的 general.architecture。"""
    with Path(path).open("rb") as handle:
        if read_exact(handle, 4, "magic") != b"GGUF":
            raise ValueError(f"{path} 不是 GGUF 文件")
        version = read_u32(handle)
        if version not in (2, 3):
            raise ValueError(f"不支持的 GGUF version={version}")
        read_u64(handle)  # tensor_count
        metadata_count = read_u64(handle)
        for _ in range(metadata_count):
            key = read_gguf_string(handle)
            value_type = read_u32(handle)
            if key == "general.architecture":
                if value_type != GGUF_STRING:
                    raise ValueError("general.architecture 不是 GGUF string")
                return read_gguf_string(handle)
            skip_gguf_value(handle, value_type)
    raise ValueError("GGUF metadata 缺少 general.architecture")


def parse_server_geometry(log_text):
    match = CONFIG_RE.search(log_text)
    if not match:
        raise ValueError("server log 缺少 Extracted model config 几何行")
    hidden_dim, num_layers, num_heads, num_kv_heads, vocab_size = (int(value) for value in match.groups())
    if hidden_dim % num_heads != 0:
        raise ValueError(f"hidden_dim={hidden_dim} 不能被 num_heads={num_heads} 整除")
    return {
        "architecture": None,
        "num_layers": num_layers,
        "hidden_dim": hidden_dim,
        "num_heads": num_heads,
        "num_kv_heads": num_kv_heads,
        "head_dim": hidden_dim // num_heads,
        "vocab_size": vocab_size,
    }


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_env_pairs(pairs):
    environment = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"--env 必须是 KEY=VALUE: {pair}")
        key, value = pair.split("=", 1)
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key) is None:
            raise ValueError(f"非法环境变量名: {key}")
        if key in environment:
            raise ValueError(f"重复环境变量: {key}")
        environment[key] = value
    return dict(sorted(environment.items()))


def detect_cuda_version(fallback):
    try:
        output = subprocess.check_output(["nvcc", "--version"], text=True, stderr=subprocess.STDOUT)
    except (OSError, subprocess.CalledProcessError):
        return fallback
    match = re.search(r"\bV(\d+\.\d+\.\d+)\b", output)
    return match.group(1) if match else fallback


def build_provenance(args):
    arm_dir = Path(args.arm_dir)
    metadata = json.loads(Path(args.metadata).read_text(encoding="utf-8"))
    server_log_text = (arm_dir / args.server_log).read_text(encoding="utf-8")
    geometry = parse_server_geometry(server_log_text)
    architecture = read_gguf_architecture(args.model)
    if not architecture:
        raise ValueError("GGUF architecture 为空")

    model_path = Path(args.model)
    tokenizer_path = Path(args.tokenizer)
    environment = parse_env_pairs(args.env)
    commits = metadata["commits"]
    paged_commit = commits["paged_serving"]
    tiny_commit = commits["tiny_llm"]
    clean_commits = (COMMIT_RE.fullmatch(paged_commit) is not None
                     and COMMIT_RE.fullmatch(tiny_commit) is not None)
    dirty = bool(commits.get("dirty", False))
    status = "valid" if clean_commits and not dirty else "unverified"
    cuda_fallback = metadata.get("software", {}).get("cuda_toolkit", "unknown")

    tokenizer = {
        "kind": "huggingface",
        "path": str(tokenizer_path),
        "sha256": sha256_file(tokenizer_path),
        "bytes": tokenizer_path.stat().st_size,
    }
    if args.tokenizer_source_url or args.tokenizer_source_revision:
        tokenizer["source"] = {}
        if args.tokenizer_source_url:
            tokenizer["source"]["url"] = args.tokenizer_source_url
        if args.tokenizer_source_revision:
            tokenizer["source"]["revision"] = args.tokenizer_source_revision

    command = [
        str(args.server), "--serve", "--backend", "tiny-llm",
        "--model-path", str(model_path), "--port", str(args.port),
        "--tokenizer", str(tokenizer_path),
    ]
    notes = (
        f"DEV-13/14 {args.arm} 臂；服务器以 env -i 受控环境启动，"
        "仅 environment 中列出的实验变量被显式设置。"
        f"cuda_archs={args.cuda_archs}。"
    )
    if dirty:
        notes += " worktree dirty，按 unverified 披露。"
    if args.notes:
        notes += " " + args.notes

    provenance = {
        "schema_version": 1,
        "status": status,
        "engine": {"name": "paged-serving", "commit": paged_commit},
        "backend": {"name": "tiny-llm", "commit": tiny_commit},
        "model": {
            "path": str(model_path),
            "sha256": sha256_file(model_path),
            "bytes": model_path.stat().st_size,
            "architecture": architecture,
            "num_layers": geometry["num_layers"],
            "hidden_dim": geometry["hidden_dim"],
            "num_heads": geometry["num_heads"],
            "num_kv_heads": geometry["num_kv_heads"],
            "head_dim": geometry["head_dim"],
            "vocab_size": geometry["vocab_size"],
            "backend_quant": args.backend_quant,
        },
        "tokenizer": tokenizer,
        "hardware": {
            "gpu": metadata["hardware"]["gpu"],
            "driver": metadata["hardware"]["driver"],
            "cuda": detect_cuda_version(cuda_fallback),
        },
        "command": command,
        "server_log": args.server_log,
        "load": {
            "ready_after_s": args.ready_after_s,
            "observed_gpu_mem_mib": args.observed_gpu_mem_mib,
        },
        "environment": environment,
        "build": {"cuda_archs": args.cuda_archs},
        "notes": notes,
    }
    if "gpu_uuid" in metadata["hardware"]:
        provenance["hardware"]["gpu_uuid"] = metadata["hardware"]["gpu_uuid"]
    if args.sweep_inputs:
        loadgen, dataset = args.sweep_inputs
        provenance["inputs_sha256"] = {
            "server": sha256_file(Path(args.server)),
            "loadgen": sha256_file(loadgen),
            "dataset": sha256_file(dataset),
        }
    return provenance


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm-dir", required=True, help="单臂结果目录")
    parser.add_argument("--metadata", required=True, help="该臂 metadata.json")
    parser.add_argument("--arm", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--server-log", default="server.log")
    parser.add_argument("--server", required=True)
    parser.add_argument("--sweep-inputs", type=Path, nargs=2, metavar=("LOADGEN", "DATASET"),
                        help="将服务程序、压测程序和数据集哈希写入结果")
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--cuda-archs", required=True)
    parser.add_argument("--backend-quant", default="W8A16")
    parser.add_argument("--ready-after-s", required=True, type=float)
    parser.add_argument("--observed-gpu-mem-mib", required=True, type=int)
    parser.add_argument("--env", action="append", default=[], help="KEY=VALUE，可重复")
    parser.add_argument("--tokenizer-source-url")
    parser.add_argument("--tokenizer-source-revision")
    parser.add_argument("--notes")
    args = parser.parse_args(argv)
    try:
        provenance = build_provenance(args)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        parser.error(str(error))
    output = Path(args.arm_dir) / "provenance.json"
    output.write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"written {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
