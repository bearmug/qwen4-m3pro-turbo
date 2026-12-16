"""CPU-only regression tests for DFlash2 v4 and its Colab launcher."""
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import colab_distill_dflash2 as train
import dflash2_torch as draft
import launch_colab_dflash2 as launch


@pytest.mark.parametrize("major,minor,gib,native,dtype,batch,accum", [
    (7, 5, 15, False, torch.float32, 4, 4),  # T4 (FP32 avoids Qwen4 >65504 FP16 overflow)
    (8, 6, 16, True, torch.float32, 4, 4),  # VRAM fallback even with native BF16
    (8, 0, 40, True, torch.bfloat16, 32, 2),  # A100
    (8, 9, 22, True, torch.bfloat16, 32, 2),  # L4
    (9, 0, 80, True, torch.bfloat16, 32, 2),  # H100
    (12, 0, 96, True, torch.bfloat16, 32, 2),  # G4
    (8, 0, 40, False, torch.float32, 4, 4),  # Fail over when BF16 support check fails
])
def test_compute_profiles(monkeypatch, major, minor, gib, native, dtype, batch, accum):
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(
        major=major, minor=minor, total_memory=gib * train.GIB))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *, including_emulation: native)
    profile = train.compute_profile(torch.device("cuda"))
    assert (profile.dtype, profile.batch_anchors, profile.grad_accum) == (dtype, batch, accum)
    assert profile.low_memory_cuda == (dtype == torch.float32)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_layer_compute_and_fp32_attention_selector(monkeypatch, dtype):
    for key, value in dict(HIDDEN_SIZE=64, INTER_SIZE=128, Q_HEADS=2, KV_HEADS=1,
                           NUM_LAYERS=1, MASK_TOKEN_ID=31).items():
        monkeypatch.setattr(draft, key, value)
    monkeypatch.setattr(draft, "DFlashConv", lambda: conv_type(hidden=64, groups=4))
    monkeypatch.setattr(draft, "CandidateSelector", lambda: selector_type(vocab_size=32, hidden=64, rank=8))
    model = draft.DFlash2DraftModel()
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(0.01)
    model.candidate_selector.predecessor_codebook.requires_grad_(False)
    model.candidate_selector.successor_codebook.requires_grad_(False)
    copied = train.make_eval_copy(model, torch.device("cpu"))
    assert copied.fc.weight.dtype == torch.bfloat16
    assert model.fc.weight.dtype == torch.float32
    assert model.candidate_selector.predecessor_codebook is copied.candidate_selector.predecessor_codebook
    torch.testing.assert_close(copied.inv_freq, model.inv_freq, rtol=0, atol=0)

    einsum = torch.einsum
    softmax = F.softmax
    seen = []

    def checked_einsum(eq, *args):
        assert not torch.is_autocast_enabled("cpu")
        assert all(t.dtype == torch.float32 for t in args)
        seen.append(eq)
        return einsum(eq, *args)

    def checked_softmax(x, *args, **kwargs):
        assert not torch.is_autocast_enabled("cpu")
        assert x.dtype == torch.float32
        return softmax(x, *args, **kwargs)

    monkeypatch.setattr(torch, "einsum", checked_einsum)
    monkeypatch.setattr(F, "softmax", checked_softmax)
    embed = torch.full((32, 64), 0.02, dtype=dtype)
    ctx = torch.full((12, 320), 0.02, dtype=dtype)
    with torch.amp.autocast("cpu", dtype=dtype):
        kv = model.build_context_kv(ctx)
        assert all(k.dtype == v.dtype == dtype for k, v in kv)
        h, sel = model.forward_blocks(torch.tensor([0]), torch.tensor([5]), kv, embed)
        assert h.dtype == dtype
        assert sel.dtype == torch.float32
        assert F.linear(h, embed).dtype == dtype
        scores = model.candidate_selector.edge_scores(torch.zeros(1, 7, dtype=torch.long), sel,
                                                        torch.zeros(1, 7, 16, dtype=torch.long))
        assert scores.dtype == torch.float32
        # FP16 score matmul overflows before scaling if autocast leaks in.
        large = torch.full((1, 1, 1, 128), 700, dtype=dtype)
        out = draft.attention_fp32(large, large[0], large[0], large, large,
                                   torch.ones((1, 1, 1, 1), dtype=torch.bool),
                                   torch.ones((1, 1, 1, 1), dtype=torch.bool))
        torch.testing.assert_close(out, large.float())
        assert torch.isfinite(draft.rms_norm(large, torch.ones(128))).all()
    assert "bhmd,htd->bhmt" in seen and "...r,...kr->...k" in seen
    assert all(v.dtype == torch.bfloat16 for v in model.export_state_dict_bf16().values())


conv_type = draft.DFlashConv
selector_type = draft.CandidateSelector


def test_runtime_q4_q8_round_scale_before_codes_and_identity_ste():
    w = torch.linspace(-0.219, 0.378, 64).reshape(1, -1).requires_grad_()
    src = w.detach().bfloat16().float()
    lo, hi = src.min(), src.max()
    s4 = ((hi - lo) / 15).bfloat16().float()
    s8 = (src.abs().max() / 127).half().float()
    for quant, expected in (
        (train.fake_quant_q4_g64_ste, ((src - lo) * s4.reciprocal()).round().clamp(0, 15) * s4 + lo),
        (draft.fake_quant_q8_row_ste, (src * s8.reciprocal()).round().clamp(-127, 127) * s8),
    ):
        out = quant(w)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        torch.testing.assert_close(torch.autograd.grad(out.sum(), w)[0], torch.ones_like(w))


def test_first_greedy_mismatch_detached_and_renormalized():
    greedy = torch.tensor([[0, 0, 1, 0, 1, 0, 0], [0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1]])
    logits = F.one_hot(greedy, 2).float().requires_grad_()
    targets = torch.zeros_like(greedy)
    valid = torch.tensor([[True] * 7, [True] * 7, [True] * 3 + [False] * 4])
    pos = train.build_pos_weights(7, 0.85, torch.device("cpu")).requires_grad_()
    actual = train.first_mismatch_weights(logits, targets, valid, pos)
    expected = valid * pos.detach()
    expected[0, 2] *= 2
    expected[2, 0] *= 2
    expected *= valid.sum(-1, keepdim=True) / expected.sum(-1, keepdim=True)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual.sum(-1), torch.tensor([7., 7., 3.]))
    assert not actual.requires_grad
    disabled = train.first_mismatch_weights(logits, targets, valid, pos, boost=1.0)
    torch.testing.assert_close(disabled[0], pos)
    torch.testing.assert_close(disabled[1], actual[1])


def trace(seq_id, val=0, gen_len=16):
    arrays = [np.zeros(1)] * 5
    return draft.TraceSeq(seq_id, val, 8, gen_len, *arrays)


def test_merge_keeps_exact_validation_objects_and_remaining_train():
    val = [trace(f"v3_r2_val_{i:03d}", 1) for i in range(60)]
    a, b, c, d = [trace(name) for name in ("train_1", "train_2", "train_3:short", "train_4")]
    long_a, long_b, long_c = [trace(name, gen_len=128) for name in ("train_1", "train_2:long", "train_3:long")]
    base = [a, *val[:30], b, c, d, *val[30:]]
    merged, count = train.merge_trace_replacements(base, [long_a, long_b, long_c, trace("train_40"),
        trace("train_4", val=1), trace(val[0].seq_id), trace(val[1].seq_id + ":long")])
    assert count == 3
    assert [s.seq_id for s in merged if s.split_val] == [s.seq_id for s in val]
    assert all(after is before for after, before in zip([s for s in merged if s.split_val], val, strict=True))
    assert all(after is expected for after, expected in zip(
        (s for s in merged if not s.split_val), (long_a, long_b, long_c, d), strict=True))
    with pytest.raises(ValueError, match="expected 60"):
        train.merge_trace_replacements(base[:-1], [long_a])
    with pytest.raises(ValueError, match="multiple replacements"):
        train.merge_trace_replacements(base, [long_a, trace("train_1:duplicate")])


def test_scaler_unscales_before_anchor_and_clip_and_overflow_skips_ema(monkeypatch):
    model = torch.nn.Linear(1, 1, bias=False)
    p = model.weight
    with torch.no_grad():
        p.fill_(1.0)
    opt = torch.optim.AdamW(model.parameters(), lr=0.1, foreach=False)
    scaler = torch.amp.GradScaler("cpu", init_scale=16)
    ema = {"weight": p.detach().clone()}
    init = {"weight": torch.zeros_like(p)}
    grads_at_clip = []
    clip = torch.nn.utils.clip_grad_norm_

    def track_clip(params, *args, **kwargs):
        grads_at_clip.append(p.grad.item())
        return clip(params, *args, **kwargs)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", track_clip)
    scaler.scale(p.sum() * 0.25).backward()
    assert p.grad.item() == 4.0
    assert train.finish_optimizer_step(model, opt, scaler, init, ema, 0.5, 0, 0.995, 1)
    assert grads_at_clip == [0.75]
    assert ema["weight"].item() < 1
    saved_ema, saved_p = ema["weight"].clone(), p.detach().clone()
    scaler.scale(p.sum() * float("inf")).backward()
    assert not train.finish_optimizer_step(model, opt, scaler, init, ema, 0.5, 0, 0.995, 2)
    assert scaler.get_scale() == 8
    torch.testing.assert_close(ema["weight"], saved_ema, rtol=0, atol=0)
    torch.testing.assert_close(p, saved_p, rtol=0, atol=0)
    assert p.grad is None


@pytest.mark.parametrize("reserved,nvml,ok", [(12.0, None, True), (12.01, None, False), (10.0, 12.01, False)])
def test_smoke_checks_peak_with_adam_live_and_restores_weights(monkeypatch, reserved, nvml, ok):
    model = torch.nn.Linear(1, 1, bias=False)
    opt = torch.optim.AdamW(model.parameters(), lr=0.1, foreach=False)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    init = {"weight": model.weight.detach().clone()}
    for name in ("synchronize", "empty_cache", "reset_peak_memory_stats"):
        monkeypatch.setattr(torch.cuda, name, lambda *_: None)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda _: reserved * train.GIB)
    monkeypatch.setattr(train, "sample_nvml_peak", lambda _: nullcontext([nvml * train.GIB if nvml else None]))
    calls = []

    def step_loss(seq):
        calls.append(seq.seq_id)
        return model.weight.sum(), {}

    def evaluate(copy, seqs, **kwargs):
        assert opt.state[model.weight]["step"].item() == 1
        assert copy.weight.dtype == torch.bfloat16 and copy is not model
        assert kwargs == {"stride": 1, "max_batches_per_seq": 1}
        calls.append(seqs[0].seq_id)

    def finish_step(ema, step):
        return train.finish_optimizer_step(model, opt, scaler, init, ema, 0.005, 0.05, 0.995, step)

    with nullcontext() if ok else pytest.raises(RuntimeError, match="exceeded 12.0 GiB"):
        train.smoke_gate(model, opt, scaler, init, [trace("short"), trace("long", gen_len=42)],
                         [trace("longest", val=1, gen_len=89)], step_loss, evaluate, finish_step,
                         torch.device("cpu"), 2, reserved_limit=train.T4_RESERVED_LIMIT)
    assert calls == ["long", "long", "longest"]
    assert not opt.state and model.weight.grad is None
    torch.testing.assert_close(model.weight, init["weight"], rtol=0, atol=0)


def usage(balance, rate, count):
    return f"Current balance: {balance} compute units\nUsage rate: {rate}/hr\nActive assignments: {count}\n"


def test_launcher_auto_cleans_between_attempts(monkeypatch):
    budget = launch.Budget(75, 10)
    events = []
    active = None

    def cli(args, timeout):
        nonlocal active
        cmd = args[0]
        if cmd == "new":
            assert active is None
            active = args[2]
            events.append(("new", active))
        elif cmd == "stop":
            events.append(("stop", active))
            active = None
        elif cmd == "usage":
            return usage(50, 5 if active else 0, int(active is not None))
        return ""

    def preflight(*_):
        if active != "T4":
            raise RuntimeError("GPU not available")

    monkeypatch.setattr(launch, "cli", cli)
    monkeypatch.setattr(launch, "preflight_session", preflight)
    monkeypatch.setattr(launch.time, "sleep", lambda _: None)
    budget.usage(before=True)
    chosen = launch.select_session(budget, "test", "AUTO")
    assert "-t4-" in chosen
    launch.stop_and_check(chosen, budget)
    assert events == [(op, gpu) for gpu in ("A100", "H100", "G4", "L4", "T4") for op in ("new", "stop")]
    assert active is None and budget.baseline == 50


def test_launcher_9_10_cu_and_fail_closed(monkeypatch):
    with pytest.raises(ValueError, match="CU cap"):
        launch.Budget(75, 10.01)
    budget = launch.Budget(75, 10)
    assert budget.stop_cu == 9
    monkeypatch.setattr(launch, "cli", lambda *_: usage(50, 0, 0))
    budget.usage(before=True)
    budget.begin_attempt()
    monkeypatch.setattr(launch, "cli", lambda *_: usage(41, 5, 1))
    with pytest.raises(launch.BudgetStop):
        budget.usage(force=True)
    budget.record_stopped(41)
    with pytest.raises(launch.BudgetStop):
        budget.begin_attempt()
    with pytest.raises(launch.AccountingError, match="ceiling exceeded"):
        budget.record_balance(39.99)
    with pytest.raises(launch.AccountingError):
        launch.parse_usage("unavailable")


def test_launcher_accounting_failure_does_not_try_another_gpu(monkeypatch):
    operations = []

    def cli(args, timeout):
        operations.append(args[0])
        return "accounting unavailable" if args[0] == "usage" and "stop" not in operations else usage(50, 0, 0)

    budget = launch.Budget(75, 10)
    budget.baseline = 50
    monkeypatch.setattr(launch, "cli", cli)
    monkeypatch.setattr(launch.time, "sleep", lambda _: None)
    with pytest.raises(launch.AccountingError):
        launch.select_session(budget, "test", "AUTO")
    assert operations == ["new", "usage", "stop", "usage"]
