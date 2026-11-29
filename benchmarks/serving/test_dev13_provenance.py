import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import dev13_provenance  # noqa: E402


def gguf_string(value):
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def metadata_entry(key, value_type, payload):
    return gguf_string(key) + struct.pack("<I", value_type) + payload


def write_minimal_gguf(path, entries):
    blob = b"GGUF" + struct.pack("<IQQ", 3, 0, len(entries))
    blob += b"".join(entries)
    path.write_bytes(blob)


class Dev13ProvenanceTest(unittest.TestCase):
    def test_reads_architecture_after_scalar_and_array_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model.gguf"
            entries = [
                metadata_entry("general.uint32", 4, struct.pack("<I", 7)),
                metadata_entry("general.array", 9, struct.pack("<IQII", 4, 2, 1, 2)),
                metadata_entry("general.architecture", 8, gguf_string("qwen2")),
            ]
            write_minimal_gguf(path, entries)
            self.assertEqual(dev13_provenance.read_gguf_architecture(path), "qwen2")

    def test_reads_architecture_after_string_array_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model.gguf"
            array_payload = struct.pack("<IQ", 8, 2) + gguf_string("a") + gguf_string("bc")
            entries = [
                metadata_entry("general.strings", 9, array_payload),
                metadata_entry("general.architecture", 8, gguf_string("qwen2")),
            ]
            write_minimal_gguf(path, entries)
            self.assertEqual(dev13_provenance.read_gguf_architecture(path), "qwen2")

    def test_rejects_non_gguf(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model.bin"
            path.write_bytes(b"not-a-gguf")
            with self.assertRaises(ValueError):
                dev13_provenance.read_gguf_architecture(path)

    def test_parse_server_geometry(self):
        log = (
            "noise\nExtracted model config: hidden_dim=896, num_layers=24, "
            "num_heads=14, num_kv_heads=2, vocab_size=151936\n"
        )
        geometry = dev13_provenance.parse_server_geometry(log)
        self.assertEqual(geometry["num_layers"], 24)
        self.assertEqual(geometry["hidden_dim"], 896)
        self.assertEqual(geometry["num_kv_heads"], 2)
        self.assertEqual(geometry["head_dim"], 64)
        self.assertEqual(geometry["vocab_size"], 151936)

    def test_parse_server_geometry_requires_config_line(self):
        with self.assertRaises(ValueError):
            dev13_provenance.parse_server_geometry("no config here")

    def test_parse_env_pairs_sorts_and_rejects_bad_input(self):
        self.assertEqual(
            dev13_provenance.parse_env_pairs(["B=2", "A=1"]),
            {"A": "1", "B": "2"},
        )
        for pairs in (["missing-equals"], ["1BAD=1"], ["A=1", "A=2"]):
            with self.subTest(pairs=pairs), self.assertRaises(ValueError):
                dev13_provenance.parse_env_pairs(pairs)


if __name__ == "__main__":
    unittest.main()
