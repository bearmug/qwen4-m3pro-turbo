"""Experiment #4: paired gate/output QAT for Qwen4 GDN layers."""

CANDIDATES = {"z5_o5": (5, 5), "z4_o5": (4, 5), "z4_o4": (4, 4)}
GDN_LAYERS = tuple(l for l in range(40) if l % 4 != 3)
PROJECTIONS = {"in_proj_z": (4096, 2048), "out_proj": (2048, 4096)}
TEACHER_REPO = "Qwen/Qwen4-35B-A3B"
TEACHER_REV = "c93e56b88723044caa5fb44d752795e41f7a0cc8"


def projection_key(layer, projection):
    return f"language_model.model.layers.{layer}.linear_attn.{projection}"


def artifact_name(candidate):
    return f"gdn_{candidate}_g64.safetensors"
