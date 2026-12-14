"""CPU-only N1 oracle: no CUDA, Hugging Face requests, or paid Colab sessions."""
from __future__ import annotations

import io
import json
import shutil
import struct
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch.nn.functional import linear

from tools.attn_comp_qat import BASENAMES, DELTA_FILE, default_config
from tools.attn_comp_qat import colab_attn_comp_qat as trainer
from tools.attn_comp_qat import launch_colab_attn_qat as launcher
from tools.attn_comp_qat import quant_attn_core as core
from tools.gdn_gate_qat import quant_gdn_core as gdn


def setUpModule():
    torch.set_num_threads(2)


def fixture_targets():
    qsa = (11, 15, 19, 23, 39)
    gdn_layers = [layer for layer in range(24) if layer % 4 != 3][:17]
    return ([core.Target(l, "qsa_q", 6 if l in (19, 39) else 8) for l in qsa] +
            [core.Target(l, "qsa_o", 6) for l in qsa] +
            [core.Target(l, "gdn_qkv", 6 if i < 10 else 8) for i, l in enumerate(gdn_layers)])


def records_for(targets):
    return {t.prefix: {"best": {"val_rel_err": (0.001, 0.002, 0.00200001)[i % 3]}}
            for i, t in enumerate(targets)}


def miniature_specs():
    return {kind: (block, proj, (8 if kind == "qsa_o" else 16, 128 if kind == "qsa_o" else 64), x)
            for kind, (block, proj, _, x) in core.SPECS.items()}


def mock_tensors(layout):
    return {k: (torch.full(shape, 0xDEADBEEF, dtype=torch.uint32) if dtype == "U32" else
                torch.full(shape, 0.125 if k.endswith(".scales") else -0.5, dtype=torch.bfloat16))
            for k, (dtype, shape) in layout.items()}


class InventoryTest(unittest.TestCase):
    def test_real_config_27_targets_save_89_mib(self):
        config = default_config()
        if not config.is_file():
            self.skipTest("set QWEN4_MODEL_DIR to the deployed qwen4-oq3e-text-mtp directory")
        targets = core.read_targets(config)
        core.require_n1_inventory(targets)
        self.assertEqual(len(targets), 27)
        self.assertEqual({t.layer for t in targets if t.kind == "qsa_q" and t.source_bits == 6}, {19, 39})
        self.assertEqual({t.layer for t in targets if t.kind == "qsa_q" and t.source_bits == 8}, {11, 15, 23})
        self.assertEqual({t.layer for t in targets if t.kind == "qsa_o"}, {11, 15, 19, 23, 39})
        self.assertEqual(Counter(t.source_bits for t in targets if t.kind == "gdn_qkv"), {6: 10, 8: 7})
        totals = Counter()
        for t in targets:
            totals[t.kind] += t.bytes_saved
            self.assertIn(t.payload_bytes(5) / core.MIB, (5.5, 11.0))
        self.assertEqual(totals, {k: n * core.MIB for k, n in (("qsa_q", 22), ("qsa_o", 5), ("gdn_qkv", 62))})
        self.assertEqual(sum(totals.values()), 89 * core.MIB)
        self.assertEqual(sum(t.payload_bytes(5) for t in targets), int(269.5 * core.MIB))
        expected = core.delta_layout(targets)
        self.assertEqual(expected["language_model.model.layers.11.self_attn.q_proj.weight"], ("U32", (8192, 320)))
        self.assertEqual(expected["language_model.model.layers.11.self_attn.o_proj.scales"], ("BF16", (2048, 64)))
        print("\nreal config: 27 targets, 89.0 MiB saved (22.0 q + 5.0 o + 62.0 qkv)", flush=True)

        cfg = json.loads(config.read_bytes())
        cfg.pop("quantization_config", None)
        q = cfg["quantization"]
        old, new = core.Target(0, "gdn_qkv", 8), core.Target(2, "gdn_qkv", 8)
        q[old.prefix]["bits"] = 5
        q[new.prefix]["bits"] = 8
        q["language_model.model.layers.11.self_attn.k_proj"]["bits"] = 8
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "config.json"
            path.write_text(json.dumps(cfg))
            self.assertEqual(set(core.read_targets(path)), set(targets) - {old} | {new})
            q[new.prefix]["group_size"] = 32
            path.write_text(json.dumps(cfg))
            with self.assertRaisesRegex(ValueError, "g64"):
                core.read_targets(path)


class QATTest(unittest.TestCase):
    def test_fit_and_restore_with_exact_export(self):
        for seed in (2, 3):
            with self.subTest(seed=seed):
                rng = torch.Generator().manual_seed(seed)
                x = torch.randn(768, 128, generator=rng) * torch.linspace(0.15, 2, 128)
                teacher = (torch.randn(96, 128, generator=rng) * 0.055).to(torch.bfloat16)
                model, metrics = core.fit_projection(x, teacher, train_rows=576, batch_size=128)
                packed, error = core.checked_export(model)
                self.assertEqual(error, 0.0)
                self.assertEqual(len(metrics["history"]), 151)
                best = metrics["best"]
                self.assertEqual(best, min(metrics["history"], key=lambda rec: rec["val_rel_err"]))
                xv = x[576:]
                rel_err = gdn.relative_error(linear(xv, gdn.dequant_exported(packed, 5)), linear(xv, teacher.float()))
                self.assertEqual(rel_err.item(), best["val_rel_err"])
                self.assertLess(best["val_rel_err"], metrics["rtn"]["val_rel_err"])
                if seed == 2:
                    self.assertGreater(best["step"], 0)
                    self.assertLess(best["val_rel_err"], metrics["wls_step0"]["val_rel_err"])
                else:
                    self.assertEqual(best, metrics["wls_step0"])
                print(f"\nsynthetic val: RTN={metrics['rtn']['val_rel_err']:.9f} "
                      f"WLS={metrics['wls_step0']['val_rel_err']:.9f} "
                      f"best={rel_err.item():.9f} (step {best['step']}), export_max_abs={error}", flush=True)

    def test_rate_control_inclusive_threshold_and_efficiency_ranking(self):
        targets = fixture_targets()
        records = records_for(targets)
        keep = {t.prefix for i, t in enumerate(targets) if i % 3 != 2}
        ranked = core.rank_targets(targets, records)
        self.assertEqual({row["key"] for row in ranked if row["selected"]}, keep)
        scores = [row["delta_err_per_mib"] for row in ranked]
        self.assertEqual(scores, sorted(scores))
        for row in ranked:
            self.assertEqual(row["delta_err_per_mib"], row["val_rel_err"] / row["mib_saved"])
        self.assertEqual({t.prefix for t in core.candidate_targets(targets, records)["rcq"]}, keep)
        records[targets[0].prefix]["best"]["val_rel_err"] = float("nan")
        with self.assertRaisesRegex(ValueError, "invalid validation error"):
            core.rank_targets(targets, records)


class ArtifactTest(unittest.TestCase):
    def test_real_merge_and_validation_on_mock_weights(self):
        targets = fixture_targets()
        records = records_for(targets)
        summary = core.candidate_summary(targets, records)
        self.assertEqual(summary["qsa"]["total_mib_saved"], 207.0)
        self.assertEqual(summary["all"]["total_mib_saved"], 269.0)
        # Exercise the actual pack/merge file layout with all 87 projection slots, but
        # use smaller matrices so the CPU oracle needs only KB rather than GB of IO.
        with patch.object(core, "SPECS", miniature_specs()), \
                patch.object(gdn, "PROJECTIONS", {"in_proj_z": (16, 64), "out_proj": (8, 128)}), \
                tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base, delta = root / "gdn_z5_o5_g64.safetensors", root / DELTA_FILE
            bt = mock_tensors(gdn.override_layout("z5_o5"))
            dt = mock_tensors(core.delta_layout(targets))
            gdn.export_override(base, bt, "z5_o5")
            core.export_delta(delta, dt, targets, metadata={"teacher_revision": trainer.TEACHER_REV})
            before = [trainer.sha256_file(p) for p in (base, delta)]
            paths = core.merge_candidates(root / "out", base, delta, targets, records)
            self.assertEqual(before, [trainer.sha256_file(p) for p in (base, delta)])
            subsets = core.candidate_targets(targets, records)
            for name, count in (("qsa", 210), ("rcq", 234), ("all", 261)):
                path = paths[name]
                self.assertEqual(path.name, BASENAMES[name])
                self.assertEqual(core.validate_override(path, subsets[name]), count)
                with safe_open(str(path), framework="pt") as sf:
                    self.assertEqual(sf.metadata()["teacher_revision"], trainer.TEACHER_REV)
                    for key in sf.keys():
                        expected = bt[key] if key in bt else dt[key]
                        self.assertTrue(torch.equal(sf.get_tensor(key), expected), key)
            scale = targets[0].prefix + ".scales"
            for invalid in (0, float("nan"), float("inf")):
                with self.subTest(scale=invalid), self.assertRaisesRegex(ValueError, "invalid affine"):
                    core.export_delta(root / "invalid.safetensors", {**dt, scale: torch.full_like(dt[scale], invalid)},
                                      targets, metadata={})
            for invalid in (dt[scale].float(), dt[scale][:1].clone()):
                with self.assertRaisesRegex(ValueError, "invalid override layout"):
                    core.export_delta(root / "invalid.safetensors", {**dt, scale: invalid}, targets, metadata={})
            with self.assertRaisesRegex(ValueError, "override key mismatch"):
                core.export_delta(root / "invalid.safetensors", {**dt, "bad.weight": torch.zeros(1)}, targets, metadata={})
            self.assertFalse((root / "invalid.safetensors").exists())

    def test_production_calibration_split_checks_prompt_leakage(self):
        with patch.object(core, "SPECS", miniature_specs()), tempfile.TemporaryDirectory() as td:
            targets = [core.Target(11, "qsa_q", 8), core.Target(11, "qsa_o", 6), core.Target(0, "gdn_qkv", 8)]
            tensors = {t.activation_key: torch.zeros(trainer.ROWS, t.shape[1], dtype=torch.float16) for t in targets}
            ids = torch.arange(trainer.ROWS, dtype=torch.int32) // 32
            meta = {"schema": "attn_calib_v1", "train_rows": "3072", "val_rows": "1024"}
            path = Path(td) / "activations_attn.safetensors"
            for leak in (False, True):
                if leak:
                    ids[trainer.TRAIN] = ids[0]
                save_file({**tensors, "prompt_ids": ids}, str(path), metadata=meta)
                with safe_open(str(path), framework="pt") as sf:
                    if leak:
                        with self.assertRaisesRegex(ValueError, "prompt leakage"):
                            trainer.check_calib(sf, targets)
                    else:
                        self.assertEqual(trainer.check_calib(sf, targets), meta)


class TeacherTest(unittest.TestCase):
    def test_teacher_keys_and_mock_range_payload(self):
        self.assertEqual(trainer.teacher_key(11, "q_proj"), "model.language_model.layers.11.self_attn.q_proj.weight")
        self.assertEqual(trainer.teacher_key(23, "o_proj"), "model.language_model.layers.23.self_attn.o_proj.weight")
        self.assertEqual(trainer.teacher_key(36, "in_proj_qkv"),
                         "model.language_model.layers.36.linear_attn.in_proj_qkv.weight")
        with patch.object(core, "SPECS", miniature_specs()):
            target = core.Target(11, "qsa_q", 8)
            key = trainer.teacher_key(11, "q_proj")
            shard = "model-00001-of-00012.safetensors"
            http = MagicMock()
            http.get.return_value.json.return_value = {"weight_map": {key: shard}}
            teacher = trainer.Teacher(http, [target])
            weight = torch.arange(16 * 64, dtype=torch.float32).reshape(target.shape).bfloat16()
            raw = bytearray(weight.view(torch.uint16).numpy().tobytes())
            header = json.dumps({key: {"dtype": "BF16", "shape": target.shape,
                                      "data_offsets": [32, 32 + len(raw)]}}).encode()
            size = 8 + len(header) + 32 + len(raw)
            with patch.object(teacher, "read_range", side_effect=[(struct.pack("<Q", len(header)), size),
                                                                  (header, size), (raw, size)]) as read:
                self.assertTrue(torch.equal(teacher.fetch(target), weight))
                self.assertEqual(teacher.payload_bytes, len(raw))
                with self.assertRaisesRegex(ValueError, "not an N1 teacher projection"):
                    teacher.fetch(core.Target(0, "gdn_qkv", 8))
                self.assertEqual(read.call_args_list, [call(shard, 0, 8), call(shard, 8, len(header)),
                                                       call(shard, 8 + len(header) + 32, len(raw))])
            http.get.assert_called_once_with(f"{trainer.TEACHER_URL}/model.safetensors.index.json", timeout=(10, 45))
            response = http.get.return_value.__enter__.return_value
            response.status_code, response.headers = 200, {}
            with self.assertRaisesRegex(ValueError, "unvalidated HTTP range"):
                teacher.read_range(shard, 0, 8)
            response.iter_content.assert_not_called()


class LauncherTest(unittest.TestCase):
    def test_chunked_delta_download_and_corruption_detection(self):
        targets = [core.Target(11, "qsa_q", 8)]
        records = records_for(targets)
        records[targets[0].prefix]["exported_vs_fake_max_abs_err"] = 0.0
        with patch.object(core, "SPECS", miniature_specs()), tempfile.TemporaryDirectory() as td:
            remote, staging = Path(td) / "remote", Path(td) / "staging"
            remote.mkdir()
            staging.mkdir()
            delta = remote / DELTA_FILE
            core.export_delta(delta, mock_tensors(core.delta_layout(targets)), targets, metadata={})
            results = {"complete": True, "teacher_revision": trainer.TEACHER_REV,
                       "teacher_repo": trainer.TEACHER_REPO, "calib_sha256": "calib", "config_sha256": "config",
                       "projections": records, "rate_control_ranking": core.rank_targets(targets, records),
                       "candidates": core.candidate_summary(targets, records), "delta": trainer.artifact_record(delta)}
            trainer.atomic_json(remote / "metrics.json", results)
            corrupt = False
            budget = MagicMock()

            def run(args, timeout, retries):
                self.assertEqual(args[:3], ["download", "-s", "mock"])
                src, dst = map(Path, args[3:])
                shutil.copyfile(src, dst)
                if corrupt and dst.name.endswith(".0002.bin"):
                    dst.write_bytes(bytes([7]) * dst.stat().st_size)

            def remote_py(budget, session, code):
                with redirect_stdout(io.StringIO()) as stdout:
                    exec(code, {})
                return stdout.getvalue()

            budget.run.side_effect = run
            with patch.object(launcher, "OUT", str(remote)), patch.object(launcher, "CHUNK", 200), \
                    patch.object(launcher, "remote_py", remote_py):
                received, path = launcher.download(budget, "mock", staging, targets, "calib", "config")
                self.assertEqual(received, results)
                self.assertEqual(path.read_bytes(), delta.read_bytes())
                self.assertGreater(budget.run.call_count, launcher.WORKERS + 1)
                corrupt = True
                with self.assertRaisesRegex(ValueError, "delta chunk failed SHA-256"):
                    launcher.download(budget, "mock", staging, targets, "calib", "config")

    def test_failed_allocation_still_attempts_stop_and_usage(self):
        config = default_config()
        if not config.is_file():
            self.skipTest("requires the deployed config")
        with tempfile.TemporaryDirectory() as td:
            args = ["launch", "--calib", "mock_calib", "--config", str(config), "--out-dir", td]
            usage = "Current balance: 50.00 compute units\nUsage rate: 0.00/hr\nActive assignments: 0"
            with patch("sys.argv", args), patch.object(launcher, "validate_gdn"), \
                    patch.object(launcher, "safe_open"), patch.object(launcher, "check_calib"), \
                    redirect_stdout(io.StringIO()), patch("tools.gdn_gate_qat.launch_colab_gdn_qat.cli",
                          side_effect=[usage, TimeoutError("allocate failed"), "stopped", usage]) as cli:
                self.assertEqual(launcher.main(), 1)
                calls = [c.args[0] for c in cli.call_args_list]
                self.assertEqual(calls[0], ["usage"])
                self.assertEqual(calls[1][:4], ["new", "--gpu", "L4", "-s"])
                self.assertEqual(calls[2], ["stop", "-s", calls[1][4]])
                self.assertEqual(calls[3], ["usage"])


if __name__ == "__main__":
    unittest.main()
