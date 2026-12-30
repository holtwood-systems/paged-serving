"""四个合成实验臂，验证配对条件，不生成任何实测证据。"""

from copy import deepcopy
import json
from pathlib import Path
import shlex
import subprocess
import sys

from test_audit_provenance import VALID
from test_validate_results import ROOT_METADATA, ResultFixture, fixture_records, fixture_summary


class PairTest(ResultFixture):
    def setUp(self):
        super().setUp()
        self.ab, self.ba = self.root / "ab", self.root / "ba"
        self.make_arm(self.ab / "graph-scalar", 1)
        self.make_arm(self.ab / "graph-batch", 2)
        self.make_arm(self.ba / "graph-batch", 3)
        self.make_arm(self.ba / "graph-scalar", 4)

    def make_arm(self, root, hour):
        self.root = root
        root.mkdir(parents=True)
        self.formal_artifacts()
        env = {"PAGED_SERVING_TINY_LLM_MAX_SEQS": "8", "TLLM_FFI_CUDA_GRAPHS": "1",
               "TLLM_BATCH_DECODE": "1" if root.name == "graph-batch" else "0"}
        meta = deepcopy(ROOT_METADATA)
        meta["commits"].update(paged_serving_dirty=False, tiny_llm_dirty=False)
        meta["hardware"]["gpu_uuid"] = "GPU-a"
        meta["build"].update(profile="release", cuda_archs="89")
        self.write_json(root / "metadata.json", meta)
        source = deepcopy(VALID)
        source["backend"]["commit"] = meta["commits"]["tiny_llm"]
        source["model"].update(path="fixture.gguf", sha256="c" * 64, backend_quant="fixture-only")
        source["tokenizer"]["path"] = "fixture tokenizer.json"
        source["hardware"].update(meta["hardware"])
        source["command"] = ["paged-serving", "--serve", "--backend", "tiny-llm",
                             "--model-path", "fixture.gguf", "--tokenizer", "fixture tokenizer.json"]
        source["environment"] = env
        source["inputs_sha256"] = {"server": "1" * 64, "loadgen": "2" * 64, "dataset": "3" * 64}
        source["build"] = {"cuda_archs": "89"}
        self.write_json(root / "provenance.json", source)
        launch = shlex.join(["env", "-i", "PATH=/bin", *(f"{k}={v}" for k, v in env.items()),
                             *source["command"]])
        (root / "server.log").write_text(
            f"# dev13_ab arm={root.name}\n# started_utc=2026-12-30T0{hour}:00:00Z\n"
            f"# launch: {launch}\nEngine ready\n# gpu_uuid=GPU-a cuda_archs=89\n"
        )
        records = [dict(fixture_records()[0], request_id=i, measured_index=i) for i in range(64)]
        for conc in (1, 2, 4, 8):
            for repeat in (1, 2, 3):
                wall = 1.0 if env["TLLM_BATCH_DECODE"] == "1" and conc > 1 else 2.0
                path, _, summary, run = self.add_run(
                    repeat=repeat, load=conc, records=records, wall=wall, environment=env,
                )
                summary["config"]["tokenizer"] = run["model"]["tokenizer"] = source["tokenizer"]["path"]
                self.write_json(path / "summary.json", summary)
                self.write_json(path / "run_metadata.json", run)

    def audit(self, expected=0):
        result = subprocess.run(
            [sys.executable, "-S", str(Path(__file__).with_name("audit_dev13_pair.py")),
             str(self.ab), str(self.ba)], capture_output=True, text=True, timeout=15,
        )
        self.assertNotIn("Traceback", result.stderr)
        self.assertEqual(result.returncode, expected, result.stderr)
        if expected:
            self.assertEqual(result.stdout, "")
            return result.stderr
        return json.loads(result.stdout)

    def change_wall(self, arm, conc, repeats, wall):
        for repeat in repeats:
            path = arm / f"paged-serving_closed_c{conc}_work_r{repeat}"
            config = json.loads((path / "summary.json").read_text())["config"]
            rows = [json.loads(line) for line in (path / "per_request.jsonl").read_text().splitlines()]
            self.write_json(path / "summary.json", fixture_summary(rows, config, wall))

    def test_comparable_orders_and_single_sweep(self):
        files = sorted(p for root in (self.ab, self.ba) for p in root.rglob("*") if p.is_file())
        before = {p: p.stat().st_mtime_ns for p in files}
        report = self.audit()
        self.assertEqual(report["status"], "comparable")
        self.assertEqual([p["ab"]["change_pct"] for p in report["points"]], [0, 100, 100, 100])
        self.assertEqual([p["ba"]["change_pct"] for p in report["points"]], [0, 100, 100, 100])
        after = {p: p.stat().st_mtime_ns for root in (self.ab, self.ba) for p in root.rglob("*") if p.is_file()}
        self.assertEqual(before, after)
        result = subprocess.run(
            [sys.executable, "-S", str(Path(__file__).with_name("dev13_summary.py")), str(self.ab)],
            capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count("2.000x"), 3)

    def test_same_sweep_twice_is_not_a_reversed_order(self):
        self.ba = self.ab
        self.assertIn("顺序", self.audit(1))

    def test_missing_formal_artifact_is_rejected(self):
        (self.ba / "graph-scalar/report.md").unlink()
        self.assertIn("missing_formal_artifact", self.audit(1))

    def test_mismatched_binary_dataset_and_device(self):
        path = self.ba / "graph-scalar/provenance.json"
        original = json.loads(path.read_text())
        for key in ("dataset", "server", "loadgen"):
            with self.subTest(key=key):
                source = deepcopy(original)
                source["inputs_sha256"][key] = "5" * 64
                self.write_json(path, source)
                self.assertIn("不一致", self.audit(1))
        original["hardware"]["gpu_uuid"] = "GPU-b"
        self.write_json(path, original)
        self.assertIn("不一致", self.audit(1))

    def test_actual_log_switch_must_match_all_runs(self):
        log = self.ba / "graph-batch/server.log"
        log.write_text(log.read_text().replace("TLLM_BATCH_DECODE=1", "TLLM_BATCH_DECODE=0"))
        self.assertIn("启动环境", self.audit(1))
        result = subprocess.run(
            [sys.executable, "-S", str(Path(__file__).with_name("dev13_summary.py")), str(self.ba)],
            capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("启动环境", result.stdout)
        self.assertNotIn("2.000x", result.stdout)

    def test_failed_request_and_partial_ttft_block_comparison(self):
        for conc in (2, 4):
            path = self.ab / f"graph-scalar/paged-serving_closed_c{conc}_work_r2"
            original = json.loads((path / "summary.json").read_text())
            rows = [json.loads(line) for line in (path / "per_request.jsonl").read_text().splitlines()]
            if conc == 2:
                rows[0].update(ok=False, error_class="http_429", error_detail="busy")
            else:
                rows[0].update(chunks=0, inter_chunk_latency_ms=[], ttft_ms=None)
            summary = fixture_summary(rows, original["config"], original["measurement_wall_secs"])
            self.save_run(path, rows, summary, json.loads((path / "run_metadata.json").read_text()))
        report = self.audit()
        self.assertEqual(report["status"], "hold")
        self.assertIn("失败", report["points"][1]["ab"]["limit"])
        self.assertIn("TTFT 缺测", report["points"][2]["ab"]["limit"])

    def test_incomplete_matrix_and_dirty_backend_are_rejected(self):
        arm = self.ba / "graph-batch"
        meta = json.loads((arm / "metadata.json").read_text())
        meta["commits"]["tiny_llm_dirty"] = True
        self.write_json(arm / "metadata.json", meta)
        self.assertIn("工作树", self.audit(1))
        meta["commits"]["tiny_llm_dirty"] = False
        self.write_json(arm / "metadata.json", meta)
        for path in arm.glob("paged-serving_closed_c8_work_r*"):
            path.rename(self.ba / path.name)
        self.assertIn("c1/2/4/8", self.audit(1))

    def test_noise_control_and_direction_are_limits_not_schema_errors(self):
        arm = self.ba / "graph-batch"
        self.change_wall(arm, 1, (1, 2, 3), 1)
        self.change_wall(arm, 2, (3,), 4)
        self.change_wall(arm, 4, (1, 2, 3), 4)
        self.change_wall(arm, 8, (1, 2, 3), 2)
        report = self.audit()
        self.assertEqual(report["status"], "hold")
        limits = " ".join(report["limitations"])
        self.assertIn("A/A", limits)
        self.assertIn("non_converged", report["points"][1]["ba"]["limit"])
        self.assertIn("方向相反", limits)
        self.assertIn("未超过重复波动", limits)
