"""Run the real A/B and sweep scripts against CPU-only command fixtures."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from test_dev13_provenance import gguf_string, metadata_entry, write_minimal_gguf


class Dev13DriverTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        serving = self.root / "benchmarks/serving"
        (serving / "datasets/synth").mkdir(parents=True)
        (serving / "datasets/synth/work.jsonl").touch()
        for name in ("dev13_ab.sh", "run_sweep.sh", "dev13_provenance.py", "audit_provenance.py"):
            shutil.copy(Path(__file__).with_name(name), serving)
        for name in ("matplotlib.py", "plots.py", "validate_results.py"):
            (serving / name).touch()
        write_minimal_gguf(self.root / "model", [
            metadata_entry("general.architecture", 8, gguf_string("qwen2")),
        ])
        (self.root / "tokenizer").write_text("{}")
        release = self.root / "target/release"
        release.mkdir(parents=True)
        self.stub(release / "loadgen", "exit 0")
        self.stub(release / "paged-serving", """
echo "$$" > "$HOME/pid"
echo "$TLLM_BATCH_DECODE" > "$HOME/batch"
echo "mask=${CUDA_VISIBLE_DEVICES-unset},order=${CUDA_DEVICE_ORDER-unset},debug=${TLLM_FFI_DEBUG-unset}"
echo "Extracted model config: hidden_dim=64, num_layers=2, num_heads=4, num_kv_heads=2, vocab_size=512"
echo "Engine ready"
exec /bin/sleep 20
""")
        self.stub(self.bin / "git", """
case "$*" in
    *"rev-parse HEAD") printf '%040d\\n' 1 ;;
    *"--is-inside-work-tree") echo true ;;
esac
""")
        self.stub(self.bin / "cargo", "exit 0")
        self.stub(self.bin / "nvcc", "echo 'V12.2.0'")
        self.stub(self.bin / "sleep", "exec /bin/sleep 0.02")
        self.stub(self.bin / "nvidia-smi", """
case "$*" in
    *--query-gpu=uuid*) printf '%s\\n' "$INVENTORY" ;;
    *--query-compute-apps=*)
        echo '0, GPU-a'
        if [ "$(cat "$HOME/batch")" = 1 ]; then OWNER=GPU-a; fi
        echo "$(cat "$HOME/pid"), $OWNER" ;;
    *--id=GPU-b*--query-gpu=compute_cap*) echo 8.9 ;;
    *--id=GPU-b*--query-gpu=memory.used*) echo 876 ;;
    *--id=GPU-b*--query-gpu=memory.total*) echo '1024 MiB' ;;
    *--id=GPU-b*--query-gpu=driver_version*) echo 555 ;;
    *--id=GPU-b*--query-gpu=name*) echo 'Test GPU B' ;;
    *) exit 3 ;;
esac
""")

    def stub(self, path, command):
        path.write_text("#!/bin/sh\n" + command + "\n")
        path.chmod(0o755)

    def run_arm(self, **overrides):
        env = {
            "PATH": f"{self.bin}:{os.environ['PATH']}",
            "HOME": str(self.root), "TMPDIR": str(self.root), "TINY_LLM_REPO": str(self.root),
            "TLLM_FFI_DEBUG": "1", "ARMS": "graph-scalar",
            "INVENTORY": "GPU-a\nGPU-b", "OWNER": "GPU-b", **overrides,
        }
        return subprocess.run(
            ["bash", "benchmarks/serving/dev13_ab.sh", "model", "tokenizer", "out"],
            cwd=self.root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, timeout=15,
        )

    def test_uses_server_gpu_and_propagates_only_explicit_settings(self):
        run = self.run_arm(CUDA_VISIBLE_DEVICES="1", CUDA_DEVICE_ORDER="PCI_BUS_ID")
        self.assertEqual(run.returncode, 0, run.stdout)
        arm = self.root / "out/graph-scalar"
        self.assertIn("mask=1,order=PCI_BUS_ID,debug=unset", (arm / "server.log").read_text())
        meta = json.loads((arm / "metadata.json").read_text())
        self.assertEqual(meta["hardware"], {
            "gpu": "Test GPU B", "vram": "1024 MiB", "driver": "555", "gpu_uuid": "GPU-b",
        })
        provenance = json.loads((arm / "provenance.json").read_text())
        self.assertEqual(provenance["hardware"]["gpu_uuid"], "GPU-b")
        self.assertEqual(provenance["build"]["cuda_archs"], "89")
        self.assertEqual(provenance["load"]["observed_gpu_mem_mib"], 876)
        self.assertEqual(provenance["environment"]["CUDA_VISIBLE_DEVICES"], "1")
        self.assertEqual(provenance["environment"]["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")
        for key, filename in (("server", "target/release/paged-serving"),
                              ("loadgen", "target/release/loadgen"),
                              ("dataset", "benchmarks/serving/datasets/synth/work.jsonl")):
            digest = hashlib.sha256((self.root / filename).read_bytes()).hexdigest()
            self.assertEqual(provenance["inputs_sha256"][key], digest)
        runs = list(arm.glob("*/run_metadata.json"))
        self.assertEqual(len(runs), 12)
        for path in runs:
            self.assertEqual(json.loads(path.read_text())["environment"], provenance["environment"])

    def test_single_device_without_process_inventory_preserves_empty_mask(self):
        run = self.run_arm(INVENTORY="GPU-b", OWNER="", CUDA_VISIBLE_DEVICES="")
        self.assertEqual(run.returncode, 0, run.stdout)
        log = self.root / "out/graph-scalar/server.log"
        self.assertIn("mask=,order=unset,debug=unset", log.read_text())

    def test_invalid_arm_lists_never_start_a_server_or_publish_results(self):
        for arms in ("", "  \t\n", "graph-scalar\ngraph-scalar", "graph-scalar unknown"):
            with self.subTest(arms=arms):
                run = self.run_arm(ARMS=arms)
                self.assertEqual(run.returncode, 2, run.stdout)
                self.assertFalse((self.root / "pid").exists())
                self.assertFalse((self.root / "out").exists())
                self.assertFalse(list(self.root.glob("dev13-ab.*")))

    def test_whitespace_separated_arms_run_once_each(self):
        run = self.run_arm(ARMS="graph-scalar\n\teager-scalar")
        self.assertEqual(run.returncode, 0, run.stdout)
        arms = {p.parent.name for p in (self.root / "out").glob("*/provenance.json")}
        self.assertEqual(arms, {"graph-scalar", "eager-scalar"})

    def test_ambiguous_device_stops_before_sweep(self):
        run = self.run_arm(OWNER="")
        self.assertNotEqual(run.returncode, 0, run.stdout)
        self.assertIn("唯一 GPU", run.stdout)
        self.assertFalse(list(self.root.rglob("run_metadata.json")))
        self.assertFalse((self.root / "out").exists())

    def test_different_device_between_arms_keeps_first_result_in_staging(self):
        run = self.run_arm(ARMS="graph-scalar graph-batch")
        self.assertNotEqual(run.returncode, 0, run.stdout)
        self.assertIn("设备不一致", run.stdout)
        self.assertEqual(len(list(self.root.rglob("graph-scalar/provenance.json"))), 1)
        self.assertFalse(list(self.root.rglob("graph-batch/metadata.json")))
        self.assertFalse((self.root / "out").exists())
