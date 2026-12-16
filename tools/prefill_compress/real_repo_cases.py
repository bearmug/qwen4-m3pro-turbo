"""Hand-labeled Track C cases. Snippets are exact source-line anchors, not search terms.

Corpus packs are fixed file lists (large files use fixed source windows). They
are separate from the annotations and never change in response to retrieval.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    path: str
    first: int = 1
    last: int | None = None


@dataclass(frozen=True)
class Evidence:
    path: str
    symbol: str
    anchor: str


@dataclass(frozen=True)
class Case:
    id: str
    pack: str
    query: str
    gold: str
    evidence: tuple[Evidence, ...]  # terminal anchor contains the source literal


RUN = "evals/run_phase2_eval.py"
BUILD = "evals/build_phase2_eval.py"
PUBLIC = "evals/run_public_unseen_v3.py"
PUB_BUILD = "evals/build_public_unseen_v3.py"
TRAIN = "tools/shorter_think/make_train_tasks.py"
COMPACT = "tools/shorter_think/collect_compact_traces.py"
DEV = "evals/build_dev_hard_200.py"
ENC = "tools/qwen4_chat_helper.py"
NEEDLE = "tools/run_longctx_needle.py"
PACKING = "tools/research_v4/sim_expert_packing.py"
TREE = "tools/sim_phase0_tree.py"
PROFILE = "tools/parse_phase0_profile.py"
MAIN = "src/main.mm"
CFG = "src/model_config.h"
DISK = "src/prefix_cache_disk.cpp"
CTX = "src/metal_ctx.mm"
PROBE = "shaders/probe_add.metal"
QMM = "shaders/qmm.metal"
QMM_H = "shaders/qmm_common.h"
DF = "src/dflash.mm"
DF_GPU = "shaders/dflash.metal"
SAMPLE = "src/sampler.h"
MTP = "src/mtp.mm"
PLE = "shaders/ple.metal"

PACKS = {
    "phase": (Source(RUN, 1, 180), Source(BUILD, 1, 320), Source(BUILD, 2301, 2355),
              Source(BUILD, 2551, 2660), Source(COMPACT), Source(TRAIN)),
    "public": (Source(PUBLIC, 1, 75), Source(PUB_BUILD), Source(DEV)),
    "tokenizer": (Source(NEEDLE), Source(ENC)),
    "packing": (Source(PACKING, 1, 180), Source(TREE, 1, 180), Source(PROFILE)),
    "probe": (Source(CTX, 1, 300), Source("src/metal_ctx.h"), Source(PROBE)),
    "config": (Source(MAIN), Source(CFG), Source("src/safetensors.h")),
    "disk": (Source(DISK), Source("src/prefix_cache_disk.h")),
    "qmm": (Source(QMM), Source(QMM_H)),
    "draft": (Source(DF, 451, 700), Source(DF_GPU), Source(SAMPLE)),
    "mtp": (Source(MTP, 501, 700), Source(PLE)),
}

E = Evidence
CASES = (
    Case("py-phase-release", "phase", "Which exact filename does the phase2 load_suite read for the release suite?", "phase2_release_240.json", (
        E(RUN, "load_suite", " / SUITE_FILES[suite]).read_text("),
        E(RUN, "SUITE_FILES", '"release": B.RELEASE_NAME'),
        E(BUILD, "RELEASE_NAME", 'RELEASE_NAME = "phase2_release_240.json"'))),
    Case("py-public-manifest", "public", "What manifest filename does the public unseen v3 load_suite verify by default?", "PUBLIC_MANIFEST.sha256", (
        E(PUBLIC, "load_suite", "manifest = B.verify_manifest(evals_dir)"),
        E(PUB_BUILD, "verify_manifest", "mpath = out_dir / MANIFEST_NAME"),
        E(PUB_BUILD, "MANIFEST_NAME", 'MANIFEST_NAME = "PUBLIC_MANIFEST.sha256"'))),
    Case("py-grade-timeout", "phase", "In grade_code_exec, what is the default number of seconds passed to the test runner when the grader has no timeout_s?", "3", (
        E(BUILD, "grade_code_exec", 'grader.get("timeout_s", CODE_TIMEOUT_S)'),
        E(BUILD, "CODE_TIMEOUT_S", "CODE_TIMEOUT_S = 3.0"))),
    Case("py-compact-timeout", "phase", "In the compact trace `attempt` function, what default timeout in seconds applies to its streaming call?", "300", (
        E(COMPACT, "attempt", "resp = R.stream_chat(base_url, payload)"),
        E(RUN, "stream_chat", "def stream_chat(base_url, payload, headers=None, timeout=REQUEST_TIMEOUT_S):"),
        E(RUN, "REQUEST_TIMEOUT_S", "REQUEST_TIMEOUT_S = 300.0"))),
    Case("py-overlap-hash", "phase", "In task_overlaps, which hash algorithm is used for the whole-message prompt fingerprint (not the single-user-message fallback)?", "sha256", (
        E(TRAIN, "task_overlaps", 'if B.prompt_hash(task["messages"]) in ref_hashes:'),
        E(BUILD, "prompt_hash", 'return hashlib.sha256("\\n".join(m["content"] for m in messages)'))),
    Case("py-fast-seed", "phase", "What integer seed prefix is used by the RNG helper called by select_fast?", "20261210", (
        E(BUILD, "select_fast", 'rng = _rng("fast", cat)'),
        E(BUILD, "_rng", '(SEED,) + parts'),
        E(BUILD, "SEED", "SEED = 20261210"))),
    Case("py-long-size", "phase", "In gen_longctx, what is the smallest target size in the unmodified size list?", "2000", (
        E(BUILD, "gen_longctx", "for k, size in enumerate(LONG_SIZES):"),
        E(BUILD, "LONG_SIZES", "LONG_SIZES = [2000, 2500, 3000, 4000, 5000, 6000, 8000, 10000]"))),
    Case("py-dev-decode", "public", "When the dev-hard builder's private test case decoder falls back from JSON, which module decompresses the base64-decoded data?", "zlib", (
        E(DEV, "main", "priv_tc = _decode_lcb_private("),
        E(PUB_BUILD, "_decode_lcb_private", "pickle.loads(zlib.decompress(base64.b64decode("))),
    Case("py-needle-reserved", "tokenizer", "How many reserved special tokens does the encoder loaded by run_longctx_needle allocate?", "276", (
        E(NEEDLE, "main", "enc_obj, _ = QH.load_encoding(args.model)"),
        E(ENC, "load_encoding", "final_vocab_size = first_special + NUM_RESERVED_SPECIAL_TOKENS"),
        E(ENC, "NUM_RESERVED_SPECIAL_TOKENS", "NUM_RESERVED_SPECIAL_TOKENS = 276"))),
    Case("py-packing-record", "packing", "In sim_expert_packing's parse_trace byte accounting, how many bytes is one STEP_DTYPE record?", "6084", (
        E(PACKING, "parse_trace", "parsed_bytes = 12 + count * STEP_DTYPE.itemsize"),
        E(TREE, "STEP_DTYPE", "assert STEP_DTYPE.itemsize == 6084"))),
    Case("py-packing-version", "packing", "Which integer trace version does the loader called by sim_expert_packing's parse_trace accept?", "1", (
        E(PACKING, "parse_trace", "seqs = load_trace(TRACE)"),
        E(TREE, "load_trace", 'if magic != b"Q4DF" or ver != 1:'))),
    Case("py-profile-draft", "packing", "For the profile parser called by profile_model, which draft_k is assumed if the DFlash2 timing regex does not match?", "7", (
        E(PACKING, "profile_model", "rows = parse_profile_text(PROFILE.read_text())"),
        E(PROFILE, "parse_profile_text", "df_k = int(m_df.group(1)) if m_df else 7"))),
    Case("cpp-probe-add", "probe", "What Metal buffer index supplies the output bound for the kernel bound to pso_add_?", "3", (
        E(CTX, "compile_library", 'pso_add_ = make("probe_add");'),
        E(PROBE, "probe_add", "constant uint& n [[buffer(3)]]"))),
    Case("cpp-probe-read", "probe", "What Metal buffer index supplies the source element offset for the kernel bound to pso_read_?", "2", (
        E(CTX, "compile_library", 'pso_read_ = make("probe_read_u32");'),
        E(PROBE, "probe_read_u32", "constant uint& offset_u32 [[buffer(2)]]"))),
    Case("cpp-config-layers", "config", "In the CLI probe's ModelConfig validation, what number of hidden layers must the checkpoint specify?", "40", (
        E(MAIN, "main", "cfg.parse(model.config(), &err) && cfg.validate(&err)"),
        E(CFG, "ModelConfig::validate", "Q4_EQ(num_hidden_layers, kNumHiddenLayers);"),
        E(CFG, "kNumHiddenLayers", "kNumHiddenLayers = 40"))),
    Case("cpp-config-kv-heads", "config", "What count of key/value heads (not query heads) passes the `ModelConfig::validate` check?", "2", (
        E(CFG, "ModelConfig::validate", "Q4_EQ(num_key_value_heads, kNumKeyValueHeads);"),
        E(CFG, "kNumKeyValueHeads", "kNumKeyValueHeads = 2"))),
    Case("cpp-disk-dflash", "disk", "What numeric flag value does `DiskPrefixCache::save` OR into the snapshot header for DFlash state?", "2", (
        E(DISK, "DiskPrefixCache::save", "(has_df ? kFlagDFlash : 0u)"),
        E(DISK, "kFlagDFlash", "kFlagDFlash = 2u"))),
    Case("cpp-disk-q8", "disk", "What numeric flag value does `DiskPrefixCache::save` OR into the snapshot header for Q8 KV?", "1", (
        E(DISK, "DiskPrefixCache::save", "(s.kv_q8 ? kFlagKvQ8 : 0u)"),
        E(DISK, "kFlagKvQ8", "kFlagKvQ8 = 1u"))),
    Case("cpp-embed-stride", "qmm", "What documented number of weight words per row is in the parameter struct used by embed_lookup_q8?", "512", (
        E(QMM, "embed_lookup_q8", "constant EmbedParams& p"),
        E(QMM_H, "EmbedParams::w_stride_u32", "Q4_U32 w_stride_u32; // 512"))),
    Case("cpp-embed-macro", "qmm", "For embed_lookup_q8's parameter struct, what type name does its shared field type macro expand to on the Metal side?", "uint", (
        E(QMM, "embed_lookup_q8", "constant EmbedParams& p"),
        E(QMM_H, "EmbedParams", "Q4_U32 token_id;"),
        E(QMM_H, "Q4_U32", "#define Q4_U32 uint\n"))),
    Case("cpp-draft-tile", "draft", "When DFlash sizes top32_partial, how many logits per tile does top32_parts assume?", "1024", (
        E(DF, "top32_partial", "I.top32_partial = ctx.alloc_buffer(kMaxDraftK * top32_parts("),
        E(SAMPLE, "top32_parts", "return (n + kTop32Tile - 1) / kTop32Tile;"),
        E(SAMPLE, "kTop32Tile", "kTop32Tile = 1024"))),
    Case("cpp-draft-capture", "draft", "For the kernel bound to DFlash pso_cap, what is the column-offset multiplier per capture slot?", "2048", (
        E(DF, "pso_cap", 'I.pso_cap = ctx.pipeline("dflash.metal", "df_capture_slice", e);'),
        E(DF_GPU, "df_capture_slice", "ulong(p.slot) * 2048u"))),
    Case("cpp-draft-swiglu", "draft", "Which exponential function is called by the kernel bound to DFlash pso_swiglu?", "exp", (
        E(DF, "pso_swiglu", 'I.pso_swiglu = ctx.pipeline("dflash.metal", "df_swiglu", e);'),
        E(DF_GPU, "df_swiglu", "act[tid] = (g / (1.0f + exp(-g))) * u;"))),
    Case("cpp-mtp-epsilon", "mtp", "What epsilon does the Metal normalization kernel bound to MTP's pso_rms add before reciprocal square root?", "0.000001", (
        E(MTP, "pso_rms", 'I.pso_rms = P("ple.metal", "mtp_rmsnorm_1p");'),
        E(PLE, "mtp_rmsnorm_1p", "rsqrt(tg_sum256(ss, scratch, tid, lane, sg) / float(p.D) + 1e-6f)"))),
)
