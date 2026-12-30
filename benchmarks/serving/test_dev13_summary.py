"""DEV-13 汇总的合成夹具。所有速率只用于核对算术。"""

import csv
import json
from pathlib import Path
import subprocess
import sys

from test_validate_results import ROOT_METADATA, ResultFixture, fixture_records


class Dev13SummaryTest(ResultFixture):
    def setUp(self):
        super().setUp()
        self.parent = self.root
        self.arm("graph-scalar")

    def arm(self, name):
        self.root = self.parent / name
        self.root.mkdir()
        self.write_json(self.root / "metadata.json", ROOT_METADATA)
        (self.root / "server.log").write_text("Engine ready\n")
        self.env = {"TLLM_FFI_CUDA_GRAPHS": "1", "TLLM_BATCH_DECODE": str(int(name.endswith("-batch")))}

    def run_summary(self, expected=0):
        result = subprocess.run(
            [sys.executable, "-S", str(Path(__file__).with_name("dev13_summary.py")), str(self.parent)],
            text=True, capture_output=True, timeout=10,
        )
        self.assertNotIn("Traceback", result.stderr)
        self.assertEqual(result.returncode, expected, result.stderr)
        return result.stdout if not expected else result.stderr

    def read_rows(self):
        with (self.parent / "ab_summary.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertTrue(rows)
        for row in rows:
            self.assertNotIn(None, row, "CSV 表头与数据列错位")
        return rows

    def sample(self, repeat, *, tokens=10, tpot=1, wall=1, load=2):
        row = fixture_records()[0]
        row.update(completion_tokens=tokens, tokens_source="usage" if tokens is not None else None,
                   chunks=1, inter_chunk_latency_ms=[], duration_ms=10 + max(0, (tokens or 0) - 1) * tpot)
        return self.add_run(repeat=repeat, wall=wall, records=[row], load=load, environment=self.env)

    def test_missing_and_extra_repeats_keep_their_own_columns(self):
        for i in (1, 3, 4, 10):
            self.sample(i, tokens=10 * i)
        self.sample(2, load=1)
        self.run_summary()
        first, second = self.read_rows()
        self.assertEqual((first["tok_s_r1"], first["tok_s_r4"]), ("", ""))
        self.assertEqual(float(first["tok_s_r2"]), 10)
        self.assertEqual(second["tok_s_r2"], "")
        self.assertEqual([float(second[f"tok_s_r{i}"]) for i in (1, 3, 4, 10)], [10, 30, 40, 100])
        self.assertEqual(float(second["tok_s_median"]), 35)

    def test_even_median_zero_and_missing_latency(self):
        self.sample(1, tokens=10, tpot=0)
        self.sample(2, tokens=20, tpot=4)
        self.sample(1, tokens=1, load=4)
        self.sample(2, tokens=2, load=4)
        self.run_summary()
        first, second = self.read_rows()
        self.assertEqual(list(first)[3:7], ["tok_s_r1", "tok_s_r2", "tok_s_r3", "tok_s_median"])
        self.assertEqual(float(first["tok_s_median"]), 15)
        self.assertEqual(float(first["tpot_p50_ms"]), 2)
        self.assertEqual(second["tpot_p50_ms"], "")
        self.assertEqual(second["tpot_p95_ms"], "")

    def test_partial_token_coverage_does_not_select_only_known_runs(self):
        self.sample(1, tokens=None)
        self.sample(2, tokens=10)
        self.run_summary()
        row, = self.read_rows()
        self.assertEqual(row["tok_s_r1"], "")
        self.assertEqual(row["tok_s_median"], "")
        self.assertEqual(row["tok_s_mean"], "")

    def test_bad_summary_or_mixed_environment_does_not_replace_csv(self):
        output = self.parent / "ab_summary.csv"
        output.write_text("previous\n")
        self.sample(1)
        path, _, summary, metadata = self.sample(2)
        metadata["environment"]["TLLM_BATCH_DECODE"] = "1"
        self.write_json(path / "run_metadata.json", metadata)
        self.assertIn("incompatible_repeats", self.run_summary(1))
        metadata["environment"]["TLLM_BATCH_DECODE"] = "0"
        self.write_json(path / "run_metadata.json", metadata)
        summary["throughput"]["output_tokens_per_second"] += 1
        self.write_json(path / "summary.json", summary)
        self.run_summary(1)
        self.assertEqual(output.read_text(), "previous\n")

    def test_no_arms_and_missing_log_are_errors(self):
        self.run_summary(1)
        self.sample(1)
        (self.root / "server.log").unlink()
        self.run_summary(1)
        self.assertFalse((self.parent / "ab_summary.csv").exists())

    def test_invalid_comparisons_never_print_a_ratio(self):
        for repeat in (1, 2, 3):
            self.sample(repeat, tokens=0)
            self.sample(repeat, load=4)
        self.arm("graph-batch")
        for repeat in (1, 2, 3):
            self.sample(repeat)
            self.sample(repeat, tokens=20 if repeat == 3 else 10, load=4)
        report = self.run_summary()
        self.assertNotRegex(report, r"\d+\.\d+x")
        self.assertIn("零", report)
        self.assertIn("non_converged", report)
        self.assertEqual(len(self.read_rows()), 4)

    def test_cannot_compare_equal_switches_or_different_hardware(self):
        for repeat in (1, 2, 3):
            self.sample(repeat)
        self.arm("graph-batch")
        self.env["TLLM_BATCH_DECODE"] = "0"
        for repeat in (1, 2, 3):
            self.sample(repeat, tokens=12)
        self.assertNotIn("1.200x", self.run_summary())
        for path in self.root.glob("*/run_metadata.json"):
            metadata = json.loads(path.read_text())
            metadata["environment"]["TLLM_BATCH_DECODE"] = "1"
            self.write_json(path, metadata)
        self.write_json(self.root / "metadata.json", {
            **ROOT_METADATA, "hardware": {**ROOT_METADATA["hardware"], "gpu_uuid": "GPU-b"},
        })
        self.assertNotIn("1.200x", self.run_summary())
