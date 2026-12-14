"""Experiment N1: rate-controlled attention QAT on production activations.

Calibration contract: attn_calib_v1 safetensors metadata, with train_rows=3072
and val_rows=1024 (strings). Store engine inputs as layers.<n>.mixed or
layers.<n>.qgated (F16/BF16/F32), in the same row order across layers. Store
prompt_ids as a 4096-element I32/I64 vector, repeating IDs for rows from the
same prompt. The leading 3072 and trailing 1024 rows must share no prompt IDs.
"""

from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[2]
MODEL = "qwen4-oq3e-text-mtp"
BASE_OVERRIDE = ROOT / "artifacts/gdn_gate_qat/gdn_z5_o5_g64.safetensors"
DELTA_FILE = "attn_q5_delta.safetensors"
BASENAMES = {
    "qsa": "attn_qsa_qo_plus_z5o5.safetensors",
    "rcq": "attn_rcq_best_plus_z5o5.safetensors",
    "all": "attn_all_q5_plus_z5o5.safetensors",
}


def default_config():
    if model_dir := os.environ.get("QWEN4_MODEL_DIR"):
        return Path(model_dir) / "config.json"
    candidates = [ROOT / "models" / MODEL, ROOT / MODEL]
    # The local golden_ref symlink points into the sibling engine checkout.
    if (ROOT / "golden_ref").is_symlink():
        candidates.append((ROOT / "golden_ref").resolve().parents[1] / MODEL)
    return next((d / "config.json" for d in candidates if (d / "config.json").is_file()),
                candidates[0] / "config.json")
