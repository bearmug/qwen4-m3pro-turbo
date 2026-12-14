"""Unit tests for the R5 MTP distill pipeline (prompt generator, trainer core, Colab launcher). unittest only (no pytest).

  /tmp/cfl_venv/bin/python3 -m unittest discover -s tools/mtp_distill -p 'test_mtp_r5.py' -v
"""
from __future__ import annotations

import json
import os
import stat
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import colab_distill_mtp as D  # noqa: E402
import colab_distill_mtp_r5 as R5  # noqa: E402
import launch_colab_r5 as L  # noqa: E402
import make_train_prompts as P  # noqa: E402
import make_train_prompts_r5 as G  # noqa: E402
import qwen4_mtp_torch as Q  # noqa: E402

REPO = HERE.parents[1]
CFL_PY = "/tmp/cfl_venv/bin/python3"
E_SMALL, V_SMALL, LM_SMALL = 16, 300, 400
BITS = {
    "mtp.fc_embedding": (4, 64), "mtp.fc_hidden": (4, 64), "self_attn.q_proj": (5, 64), "self_attn.k_proj": (5, 64),
    "self_attn.v_proj": (5, 64), "self_attn.o_proj": (6, 64), "shared_expert.gate_proj": (8, 128),
    "shared_expert.up_proj": (8, 128), "shared_expert.down_proj": (8, 128), "shared_expert_gate": (8, 64),
    "input_mix_weight_down": (6, 64), "input_mix_weight_up": (5, 64), "block_inject_weight": (6, 64),
}


# --------------------------------------------------------------------------------------------------------------
# synthetic fixtures (real tensor shapes/bit-widths, 16 experts, tiny vocab) -- CPU, seconds
# --------------------------------------------------------------------------------------------------------------
def _bits_for(name):
    for k, v in BITS.items():
        if name.endswith(k) or k in name:
            return v
    raise KeyError(name)


def _put_q(t, name, w, bits, gs):
    wq, s, b = Q.quantize_mlx_affine(torch.as_tensor(w), bits, gs)
    t[name + ".weight"] = ("U32", tuple(wq.shape), wq)
    sb, bb = Q.f32_to_bf16_bits(s.float().numpy()), Q.f32_to_bf16_bits(b.float().numpy())
    t[name + ".scales"] = ("BF16", tuple(sb.shape), sb)
    t[name + ".biases"] = ("BF16", tuple(bb.shape), bb)


def make_synth_pack(seed=0) -> Q.Pack:
    rng = np.random.default_rng(seed)
    t = {}
    for name, sp in Q.trainable_specs().items():
        if sp[0] == "q":
            K, N = sp[1], sp[2]
            bits, gs = _bits_for(name)
            _put_q(t, name, rng.standard_normal((N, K)).astype(np.float32) * 0.02, bits, gs)
        elif name.endswith("mlp.gate.weight"):
            a = Q.f32_to_bf16_bits(rng.standard_normal((E_SMALL, 2048)).astype(np.float32) * 0.05)
            t[name] = ("BF16", a.shape, a)
        else:
            a = Q.f32_to_bf16_bits(rng.standard_normal(sp[1]).astype(np.float32) * 0.1)
            t[name] = ("BF16", a.shape, a)
    for p, (N, K) in {"gate": (512, 2048), "up": (512, 2048), "down": (2048, 512)}.items():
        w = rng.standard_normal((E_SMALL * N, K)).astype(np.float32) * 0.02
        wq, s, b = Q.quantize_mlx_affine(torch.as_tensor(w), 4, 64)
        base = f"mtp.layers.0.mlp.switch_mlp.{p}_proj"
        t[base + ".weight"] = ("U32", (E_SMALL, N, wq.shape[1]), wq.reshape(E_SMALL, N, -1))
        sb, bb = Q.f32_to_bf16_bits(s.float().numpy()), Q.f32_to_bf16_bits(b.float().numpy())
        t[base + ".scales"] = ("BF16", (E_SMALL, N, sb.shape[1]), sb.reshape(E_SMALL, N, -1))
        t[base + ".biases"] = ("BF16", (E_SMALL, N, bb.shape[1]), bb.reshape(E_SMALL, N, -1))
    _put_q(t, "embed", rng.standard_normal((V_SMALL, 2048)).astype(np.float32), 8, 64)
    _put_q(t, "draft_lm", rng.standard_normal((LM_SMALL, 2048)).astype(np.float32) * 0.05, 4, 64)
    return Q.Pack(t)


def synth_trace_rec(L_, rng):
    rec = np.zeros(L_, Q.TRACE_REC)
    rec["pos"] = np.arange(L_)
    rec["tok_in"] = rng.integers(0, V_SMALL, L_)
    rec["next_tok"] = np.roll(rec["tok_in"], -1)
    rec["h"] = Q.f32_to_bf16_bits(rng.standard_normal((L_, Q.HYPER)).astype(np.float32))
    rec["ids"] = np.stack([rng.permutation(LM_SMALL)[:32] for _ in range(L_)])
    rec["lg"] = Q.f32_to_bf16_bits(np.sort(rng.standard_normal((L_, 32)).astype(np.float32) * 2, axis=1)[:, ::-1].copy())
    return rec


def synth_seqs(n, L_=10, seed=3):
    rng = np.random.default_rng(seed)
    return [Q.TraceSeq(0, np.zeros(0, np.int32), synth_trace_rec(L_, rng)) for _ in range(n)]


def write_q4mt(path, seqs):
    with open(path, "wb") as f:
        f.write(b"Q4MT" + struct.pack("<II", 1, len(seqs)))
        for s in seqs:
            f.write(struct.pack("<III", len(s.rec), s.start_pos, len(s.prompt_ids)))
            f.write(np.asarray(s.prompt_ids, "<i4").tobytes())
            f.write(s.rec.tobytes())


_PACK = None
_R3 = None


def pack():
    global _PACK
    if _PACK is None:
        _PACK = make_synth_pack()
    return _PACK


def r3_like_override(tmp: Path) -> Path:
    """Stand-in for distill_r3/mtp_override.safetensors: base head nudged by 2 teacher-forced steps, exported."""
    global _R3
    if _R3 is None:
        torch.manual_seed(0)
        m = Q.MtpHeadTorch(pack(), qat=True)
        ex = D.make_example(synth_seqs(1, 10, seed=9)[0], "bf16", dict(temperature=1.0, top_k=20, top_p=0.95), 0, 10, "cpu")
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        for _ in range(2):
            loss, _ = D.multi_step_loss(m, ex, 3, forced=True)
            opt.zero_grad()
            loss.backward()
            opt.step()
        _R3 = m.export_override()
    path = tmp / "r3.safetensors"
    Q.st_write(path, _R3, {"format": "mlx"})
    return path


def warm_model(tmp: Path):
    m = Q.MtpHeadTorch(pack(), qat=True)
    m.load_override(str(r3_like_override(tmp)))
    return m


# --------------------------------------------------------------------------------------------------------------
class PromptGeneratorTests(unittest.TestCase):
    def _run(self, out: Path, seed=5):
        py = CFL_PY if os.path.exists(CFL_PY) else sys.executable
        t0 = time.time()
        p = subprocess.run([py, str(HERE / "make_train_prompts_r5.py"), "--seed", str(seed), "--out", str(out)],
                           capture_output=True, text=True, timeout=120)
        dt = time.time() - t0
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        return p.stdout, dt

    def test_real_run_200_tokenized_zero_contamination_deterministic(self):
        try:
            G.resolve_model_dir(None)
            hold = G.resolve_holdout(None)
        except SystemExit as e:
            self.skipTest(str(e))
        with tempfile.TemporaryDirectory() as d:
            out, out2 = Path(d) / "a.jsonl", Path(d) / "b.jsonl"
            stdout, dt = self._run(out)
            self.assertLess(dt, 5.0, f"generation took {dt:.2f}s")
            self.assertIn("contamination_collisions=0", stdout)
            rows = [json.loads(l) for l in out.read_text().splitlines()]
            self.assertEqual(len(rows), 200)
            self.assertEqual([r["split"] for r in rows], ["train"] * 160 + ["val"] * 40)  # val LAST (== last 40 traces)
            self.assertEqual(len({r["id"] for r in rows}), 200)
            for r in rows:  # schema read by tools/dump_mtp_traces.mm
                self.assertEqual(r["max_new"], 128)
                self.assertTrue(r["id"].startswith("r5_"))
                self.assertTrue(isinstance(r["prompt_ids"], list) and 8 <= len(r["prompt_ids"]) <= 1500)
                self.assertTrue(all(isinstance(t, int) and 0 <= t < 248320 for t in r["prompt_ids"]))
            self.assertEqual({r["category"] for r in rows}, {"coding", "reasoning", "json", "tool_call", "analysis"})
            self.assertEqual(sum(1 for r in rows if r["tools"]), 35)
            self.assertEqual(len({tuple(r["prompt_ids"]) for r in rows}), 200)
            # chat-template markers: <|im_start|>-style specials present, tool prompts carry the schema (longer)
            self.assertGreater(np.mean([len(r["prompt_ids"]) for r in rows if r["tools"]]), np.mean([len(r["prompt_ids"]) for r in rows if not r["tools"]]) * 0.9)
            # independent contamination audit (does not reuse the generator's audit function)
            srcs = [REPO / "evals/phase2_release_240.json", REPO / "evals/phase2_fast_50.json", hold]
            self.assertTrue(all(s.is_file() for s in srcs))
            total = 0
            for s in srcs:
                strings = P.collect_strings(json.loads(s.read_text()), [])
                shim = [{"id": r["id"], "messages": [{"content": r["messages"][0]["content"] + (" " + json.dumps(r["tools"]) if r["tools"] else "")}]} for r in rows]
                total += len(P.check_no_overlap(shim, strings))
            self.assertEqual(total, 0)
            # determinism + seed sensitivity
            self._run(out2)
            self.assertEqual(out.read_bytes(), out2.read_bytes())
            self._run(Path(d) / "c.jsonl", seed=6)
            self.assertNotEqual(out.read_bytes(), (Path(d) / "c.jsonl").read_bytes())

    def test_contamination_audit_detects_leaks(self):
        prompts = G.build_prompts(5)
        self.assertEqual(len(prompts), 200)
        self.assertEqual(sum(p["split"] == "val" for p in prompts), 40)
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "leak.json"
            src.write_text(json.dumps({"tasks": [{"prompt": "see: " + prompts[17]["messages"][0]["content"] + " thanks"},
                                                 {"prompt": prompts[120]["messages"][0]["content"]}]}))
            coll = G.contamination_collisions(prompts, [src])
            self.assertTrue({prompts[17]["id"], prompts[120]["id"]} <= set(coll["leak.json"]))  # (+ templated siblings sharing 6-word shingles)
            self.assertEqual(G.contamination_collisions(prompts[:0], [src])["leak.json"], [])
        # coding val holds out whole problem specs: no spec text shared between splits
        def spec(p):
            return next((t for t in G.CODE_TASKS if t in p["messages"][0]["content"]), None)
        tr = {spec(p) for p in prompts if p["category"] == "coding" and p["split"] == "train"}
        va = {spec(p) for p in prompts if p["category"] == "coding" and p["split"] == "val"}
        self.assertTrue(va and tr and not (tr & va))


# --------------------------------------------------------------------------------------------------------------
class TrainerCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.tdir = Path(cls.tmp.name)
        cls.sampling = dict(temperature=1.0, top_k=20, top_p=0.95)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_depth_weights_kmax3_loss_is_weighted_sum(self):
        self.assertEqual(R5.DEPTH_WEIGHTS, (1.0, 0.7, 0.5))
        self.assertEqual(D.depth_weights(3), R5.DEPTH_WEIGHTS)
        m = warm_model(self.tdir)
        ex = D.make_example(synth_seqs(1, 12)[0], "bf16", self.sampling, 0, 12, "cpu")
        per = [float(D.multi_step_loss(m, ex, 3, w, forced=True)[0]) for w in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
        full, st = D.multi_step_loss(m, ex, 3, R5.DEPTH_WEIGHTS, forced=True)
        self.assertAlmostEqual(float(full), 1.0 * per[0] + 0.7 * per[1] + 0.5 * per[2], places=4)
        self.assertTrue({"kl1", "kl2", "kl3", "exp_acc3"} <= set(st) and "kl4" not in st)
        ev = {"kl1": 1.0, "kl2": 2.0, "kl3": 4.0, "exp_acc1": 0.8, "exp_acc2": 0.5, "exp_acc3": 0.5}
        self.assertAlmostEqual(R5.val_score(ev), 1.0 + 1.4 + 2.0)
        self.assertAlmostEqual(R5.accept_proxy(ev), 0.8 + 0.4 + 0.2)

    def test_lr_schedule(self):
        f = lambda s: R5.lr_at(s, 200, 8e-6, 1e-6, 15)  # noqa: E731
        self.assertAlmostEqual(f(1), 8e-6 / 15)
        self.assertAlmostEqual(f(15), 8e-6)
        self.assertAlmostEqual(f(200), 1e-6)
        self.assertTrue(all(f(s) >= f(s + 1) for s in range(15, 200)))
        self.assertTrue(all(1e-6 - 1e-12 <= f(s) <= 8e-6 + 1e-12 for s in range(15, 201)))

    def test_anchor_l2_and_finite_clipped_gradients(self):
        m = warm_model(self.tdir)
        ps = list(m.plist.parameters())
        p0 = [p.detach().clone() for p in ps]
        self.assertEqual(float(R5.anchor_penalty(ps, p0, 0.02).detach()), 0.0)  # zero at the R3 anchor
        with torch.no_grad():
            ps[0].add_(0.1)
        pen = R5.anchor_penalty(ps, p0, 0.02)
        self.assertAlmostEqual(float(pen.detach()), 0.5 * 0.02 * 0.01 * ps[0].numel(), delta=1e-4 * ps[0].numel() * 1e-2 + 1e-6)
        pen.backward()
        self.assertTrue(torch.allclose(ps[0].grad, torch.full_like(ps[0], 0.02 * 0.1), atol=1e-5))
        self.assertEqual(float(ps[1].grad.abs().max()), 0.0)
        m.zero_grad()
        with torch.no_grad():
            for p, q in zip(ps, p0):
                p.copy_(q)
        ex = D.make_example(synth_seqs(1, 12)[0], "bf16", self.sampling, 0, 12, "cpu")
        loss, _ = D.multi_step_loss(m, ex, 3, R5.DEPTH_WEIGHTS, forced=True)
        (loss + R5.anchor_penalty(ps, p0, 0.02)).backward()
        gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 0.5))
        self.assertTrue(np.isfinite(gn) and gn > 0)
        grads = [p.grad for p in m.parameters() if p.grad is not None]
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))
        post = float(torch.sqrt(sum((g.float() ** 2).sum() for g in grads)))
        self.assertLessEqual(post, 0.5 + 1e-4)

    def test_ema_tracking_and_swap(self):
        m = warm_model(self.tdir)
        ema = R5.Ema(m, 0.995)
        sd0 = {k: v.clone() for k, v in m.state_dict().items()}
        for k, v in ema.shadow.items():  # step 0: EMA == R3 weights exactly
            self.assertTrue(torch.equal(v.float(), sd0[k]))
        with torch.no_grad():
            for p in m.parameters():
                p.add_(1.0)
        ema.update(m)
        for k, v in ema.shadow.items():
            self.assertTrue(torch.allclose(v, sd0[k].double() * 0.995 + (sd0[k].double() + 1.0) * 0.005, atol=1e-6), k)
        raw = {k: v.clone() for k, v in m.state_dict().items()}
        with ema.applied(m):
            self.assertTrue(all(torch.equal(v, ema.shadow[k].to(v.dtype)) for k, v in m.state_dict().items()))
        self.assertTrue(all(torch.equal(v, raw[k]) for k, v in m.state_dict().items()))  # raw restored
        for _ in range(2000):
            ema.update(m)  # converges to raw
        self.assertTrue(all(torch.allclose(ema.shadow[k].float(), raw[k], atol=1e-3) for k in raw))

    def test_run_r5_step0_preserved_and_strict_gate(self):
        seqs = synth_seqs(3, 10, seed=5)
        # (a) lr=0 / no anchor drift: weights never move -> nothing beats step0 -> gate closed, step-0 == independent R3 eval
        m = warm_model(self.tdir)
        indep = D.evaluate(m, seqs[2:], "bf16", self.sampling, 2048, 3, "cpu")
        res = R5.run_r5(m, seqs[:2], seqs[2:], dict(steps=4, lr=0.0, lr_min=0.0, warmup_steps=1, eval_every=2, grad_accum=1, act_fmt="bf16", forced_prob=1.0), "cpu", log=lambda *_: None)
        mt = res["metrics"]
        self.assertAlmostEqual(mt["step0_val"], R5.val_score(indep), places=6)
        self.assertEqual(mt["eval_history"][0]["step"], 0)
        self.assertFalse(mt["gate_passed"])
        self.assertIsNone(res["best_state"])
        self.assertEqual(mt["best_step"], 0)
        self.assertEqual(mt["skipped_steps"], 0)
        for k, v in m.state_dict().items():
            self.assertTrue(torch.equal(v.cpu(), res["state0"][k]), k)
        # (b) real update on the val seq itself: gate opens, winner strictly beats step0, raw & EMA both tracked
        m = warm_model(self.tdir)
        res = R5.run_r5(m, seqs[2:], seqs[2:], dict(steps=6, lr=3e-3, lr_min=1e-3, warmup_steps=1, eval_every=2, grad_accum=1, act_fmt="bf16", forced_prob=1.0, anchor_wd=0.02), "cpu", log=lambda *_: None)
        mt = res["metrics"]
        self.assertTrue(mt["gate_passed"], mt["eval_history"])
        self.assertLess(mt["best_val"], mt["step0_val"])
        self.assertLessEqual(min(mt["best_raw_val"], mt["best_ema_val"]), mt["best_val"] + 1e-9)
        self.assertIn(res["best_source"], ("raw", "ema"))
        self.assertTrue(np.isfinite(mt["best_raw_val"]) and np.isfinite(mt["best_ema_val"]))
        self.assertEqual([e["step"] for e in mt["eval_history"]], [0, 2, 4, 6])
        self.assertTrue(all(np.isfinite(h["grad_norm"]) for h in mt["history_tail"]))
        self.assertGreater(mt["val_accept_proxy"], 0.0)
        self.assertEqual(mt["depth_weights"], [1.0, 0.7, 0.5])

    def test_main_cli_end_to_end_export_format(self):
        d = self.tdir / "e2e"
        d.mkdir()
        pk = d / "pack.safetensors"
        pack().save(pk)
        init = r3_like_override(self.tdir)
        traces = d / "traces.bin"
        seqs = synth_seqs(4, 10, seed=11)
        write_q4mt(traces, seqs)
        out = d / "out"
        argv = ["colab_distill_mtp_r5.py", "--pack", str(pk), "--traces", str(traces), "--init-override", str(init), "--out-dir", str(out),
                "--no-parity-gate", "--steps", "6", "--lr", "3e-3", "--lr-min", "1e-3", "--warmup-steps", "1", "--eval-every", "2",
                "--grad-accum", "1", "--val-count", "1", "--expect-seqs", "4", "--act-fmt", "bf16", "--forced-prob", "1.0", "--max-len", "64"]
        # val == the LAST trace; train on all but last (distinct seqs): result may or may not improve, but the contract must hold
        with mock.patch.object(sys, "argv", argv):
            self.assertEqual(R5.main(), 0)
        m = json.loads((out / "distill_metrics.json").read_text())
        for k in ("step0_val", "best_raw_val", "best_ema_val", "val_accept_proxy", "improved"):
            self.assertIn(k, m)
        self.assertIsInstance(m["improved"], bool)
        ov = out / "mtp_override.safetensors"
        self.assertEqual(ov.exists(), m["improved"])
        if m["improved"]:
            self.assertLess(min(m["best_raw_val"], m["best_ema_val"]), m["step0_val"])
            self.assertLess(m["val_exported"], m["step0_val"])
            # identical tensor names/dtypes/shapes to the R3 override (== what src/mtp.mm loads)
            a, b = Q.StFile(init), Q.StFile(ov)
            self.assertEqual(sorted(a.names()), sorted(b.names()))
            for n in a.names():
                (da, sa, _), (db, sb, _) = a.get(n), b.get(n)
                self.assertEqual((da, tuple(sa)), (db, tuple(sb)), n)
        # gate closed: lr=0 can never beat step0 -> no override file, improved False
        out2 = d / "out2"
        argv2 = argv[:]
        argv2[argv2.index(str(out))] = str(out2)
        argv2[argv2.index("--lr") + 1] = "0"
        argv2[argv2.index("--lr-min") + 1] = "0"
        with mock.patch.object(sys, "argv", argv2):
            self.assertEqual(R5.main(), 0)
        m2 = json.loads((out2 / "distill_metrics.json").read_text())
        self.assertFalse(m2["improved"])
        self.assertFalse((out2 / "mtp_override.safetensors").exists())
        self.assertEqual(m2["n_val"], 1)


# --------------------------------------------------------------------------------------------------------------
class LauncherTests(unittest.TestCase):
    def test_plan_dry_run_never_touches_colab(self):
        with tempfile.TemporaryDirectory() as d:
            marker = Path(d) / "colab_called"
            fake = Path(d) / "bin" / "colab"
            fake.parent.mkdir()
            fake.write_text(f"#!/bin/sh\necho called >> {marker}\nexit 9\n")
            fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
            env = {**os.environ, "PATH": f"{fake.parent}:{os.environ['PATH']}"}
            p = subprocess.run([sys.executable, str(HERE / "launch_colab_r5.py"), "--plan"], capture_output=True, text=True, env=env, timeout=60)
            self.assertEqual(p.returncode, 0, p.stderr)
            plan = json.loads(p.stdout)
            self.assertFalse(marker.exists(), "--plan must not call the colab CLI")
            self.assertEqual(plan["gpu"], "L4")
            self.assertLessEqual(plan["caps"]["max_cu"], 8)
            self.assertLessEqual(plan["caps"]["max_wall_min"], 90)
            self.assertEqual(plan["parallel_workers"], 4)
            self.assertEqual(plan["chunk_bytes"], 40 * 1024 * 1024)
            self.assertEqual(plan["env"]["COLAB_CLI_RETRIES"], "1")
            names = {Path(u["remote"]).name for u in plan["uploads"]}
            self.assertEqual(names, {"traces_r5.bin", "mtp_golden_r5.bin", "init_override_r3.safetensors", "mtp_base_pack.safetensors"})
            self.assertTrue(any(u["local"].endswith("artifacts/distill_r3/mtp_override.safetensors") for u in plan["uploads"]))
            for flag in ("--kmax 3", "--lr 8e-6", "--anchor-wd 0.02", "--grad-clip 0.5", "--ema-decay 0.995", "--eval-every 20", "--val-count 40", "--steps 200"):
                self.assertIn(flag, plan["remote_cmd"])
            self.assertTrue(any("colab stop" in f for f in plan["finally"]) and any("colab usage" in f for f in plan["finally"]))
            self.assertTrue(any("distill_r5" in x for x in [plan["publish_dir"]]))
            # caps are enforced
            for bad in (["--max-cu", "9"], ["--max-wall-min", "91"]):
                q = subprocess.run([sys.executable, str(HERE / "launch_colab_r5.py"), "--plan", *bad], capture_output=True, text=True, env=env, timeout=60)
                self.assertEqual(q.returncode, 2, bad)
            self.assertFalse(marker.exists())

    def test_finally_always_stops_and_checks_usage(self):
        calls = []
        usage = "Current balance: 100.00 compute units\nUsage rate: 0.00/hr\nActive assignments: 0\n"

        def fake_cli(args, timeout):
            calls.append(args[0])
            if args[0] == "new":
                raise subprocess.CalledProcessError(1, ["colab", "new"], "", "no GPU")
            return usage if args[0] == "usage" else "ok\n"

        with tempfile.TemporaryDirectory() as d:
            files = []
            for n in ("t.bin", "g.bin", "i.safetensors", "p.safetensors"):
                f = Path(d) / n
                f.write_bytes(b"x" * 16)
                files.append(str(f))
            argv = ["--traces", files[0], "--golden", files[1], "--init-override", files[2], "--pack", files[3], "--out-dir", str(Path(d) / "o")]
            with mock.patch.object(L, "cli", fake_cli):
                rc = L.main(argv)
        self.assertEqual(rc, 1)
        self.assertEqual(calls[0], "usage")
        self.assertIn("new", calls)
        self.assertEqual(calls[-2:], ["stop", "usage"])

    def test_parse_usage_and_budget_caps(self):
        b, r, c = L.parse_usage("Current balance: 12.50 compute units\nUsage rate: 1.76/hr\nActive assignments: 1\n")
        self.assertEqual((b, r, c), (12.5, 1.76, 1))
        with self.assertRaises(ValueError):
            L.parse_usage("garbage")
        bud = L.Budget(90, 8)
        bud.rate = 6.0  # 6 CU/h with an 8 CU cap (7 CU usable) => 70 min < 90 min wall limit
        self.assertAlmostEqual(bud.limit - bud.start, 3600 * 7 / 6.0, delta=1.0)
        bud.rate = 1.0
        self.assertAlmostEqual(bud.limit - bud.start, 90 * 60, delta=1.0)


if __name__ == "__main__":
    unittest.main()
