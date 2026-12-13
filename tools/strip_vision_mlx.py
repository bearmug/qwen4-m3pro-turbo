#!/usr/bin/env python
"""Strip vision_tower.* tensors and vision_config from an MLX safetensors snapshot.

Run with a Python environment that has `mlx` installed (`mlx.core`).

Design notes:
- mx.load / mx.save_safetensors preserve bfloat16, uint32, uint8 and float8
  dtypes exactly (safetensors.numpy cannot represent bfloat16). mx.load is lazy,
  so only the kept tensors of ONE shard are materialised at a time.
- Tensor names/sizes are read from the safetensors JSON header (no data read).
- Only shards containing vision tensors are rewritten (tmp file + atomic replace).
- config.json: only "vision_config" is removed. image_token_id & friends are kept
  (Qwen4 exp ModelConfig: vision_config None => no vision tower; token ids are
  harmless). omlx text_only conversion additionally drops them; not needed here.
"""
import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
import tempfile

VISION_PREFIXES = ("vision_tower.", "visual.", "vision_model.")
# Also match with a leading "model." / "language_model." style wrapper.
_WRAPPERS = ("", "model.")


def is_vision_key(name):
    for w in _WRAPPERS:
        if w and not name.startswith(w):
            continue
        if name[len(w):].startswith(VISION_PREFIXES):
            return True
    return False


_DTYPE_BYTES = {
    "F64": 8, "I64": 8, "U64": 8, "F32": 4, "I32": 4, "U32": 4, "F16": 2,
    "BF16": 2, "I16": 2, "U16": 2, "I8": 1, "U8": 1, "BOOL": 1,
    "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1, "F4": 1,
}


def read_header(path):
    """Return (header_dict_without___metadata__, metadata, data_start)."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(n))
    meta = hdr.pop("__metadata__", None)
    return hdr, meta, 8 + n


def tensor_nbytes(info):
    s, e = info["data_offsets"]
    return e - s


def human(n):
    return f"{n / 2**30:.3f} GiB ({n} bytes)"


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def strip(model_dir, dry_run=False, log=print):
    import mlx.core as mx

    cfg_path = os.path.join(model_dir, "config.json")
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    if not os.path.isfile(idx_path):
        raise SystemExit(f"missing {idx_path}")
    with open(idx_path) as f:
        index = json.load(f)
    weight_map = index["weight_map"]

    vision_keys = [k for k in weight_map if is_vision_key(k)]
    affected = sorted({weight_map[k] for k in vision_keys})
    log(f"vision tensors in index: {len(vision_keys)}; affected shards: {affected}")

    # Config
    cfg_changed = False
    if os.path.isfile(cfg_path):
        with open(cfg_path) as f:
            cfg = json.load(f)
        if "vision_config" in cfg:
            cfg_changed = True
            log("config.json: will remove vision_config")
            if not dry_run:
                orig = cfg_path + ".orig"
                if not os.path.exists(orig):
                    shutil.copy2(cfg_path, orig)
                cfg.pop("vision_config")
                write_json(cfg_path, cfg)
    else:
        log("config.json not found; skipping")

    removed_count = 0
    removed_bytes = 0
    file_bytes_reclaimed = 0
    new_map = dict(weight_map)
    for shard in affected:
        spath = os.path.join(model_dir, shard)
        hdr, meta, _ = read_header(spath)
        drop = [k for k in hdr if is_vision_key(k)]
        keep = [k for k in hdr if not is_vision_key(k)]
        dbytes = sum(tensor_nbytes(hdr[k]) for k in drop)
        removed_count += len(drop)
        removed_bytes += dbytes
        for k in drop:
            new_map.pop(k, None)
        # index entries pointing at this shard that the shard lacks: drop too
        for k in [k for k in vision_keys if weight_map[k] == shard]:
            new_map.pop(k, None)
        action = "delete (empty)" if not keep else f"rewrite keeping {len(keep)}"
        log(f"{shard}: drop {len(drop)} tensors ({human(dbytes)}), {action}")
        if dry_run:
            continue
        old_size = os.path.getsize(spath)
        if not keep:
            os.remove(spath)
            file_bytes_reclaimed += old_size
            continue
        arrays = mx.load(spath)  # lazy
        kept = {k: arrays[k] for k in keep}
        fd, tmp = tempfile.mkstemp(suffix=".tmp.safetensors", dir=model_dir)
        os.close(fd)
        try:
            mx.save_safetensors(tmp, kept, metadata=meta or {"format": "mlx"})
        finally:
            del arrays, kept
        os.replace(tmp, spath)
        file_bytes_reclaimed += old_size - os.path.getsize(spath)

    if not dry_run and vision_keys:
        index["weight_map"] = new_map
        md = index.setdefault("metadata", {})
        if "total_size" in md:
            md["total_size"] = max(0, int(md["total_size"]) - removed_bytes)
        write_json(idx_path, index)

    tag = "DRY-RUN would remove" if dry_run else "removed"
    log(f"{tag}: {removed_count} tensors, {human(removed_bytes)} tensor data; "
        f"file bytes reclaimed: {human(file_bytes_reclaimed)}"
        + ("" if not dry_run else " (not measured in dry-run)")
        + f"; vision_config {'present' if cfg_changed else 'absent'}")
    return {"count": removed_count, "bytes": removed_bytes,
            "file_bytes": file_bytes_reclaimed, "cfg": cfg_changed}


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _raw_tensors(path):
    """name -> (dtype_str, shape, raw bytes) read straight from the file."""
    hdr, _, start = read_header(path)
    out = {}
    with open(path, "rb") as f:
        for k, info in hdr.items():
            s, e = info["data_offsets"]
            f.seek(start + s)
            out[k] = (info["dtype"], info["shape"], f.read(e - s))
    return out


def self_test():
    import mlx.core as mx

    tmp = tempfile.mkdtemp(prefix="strip_vision_test_")
    try:
        def mk(shape, dt, seed):
            a = mx.random.uniform(shape=shape, key=mx.random.key(seed)) * 100
            if dt == mx.uint32:
                return a.astype(mx.uint32)
            return a.astype(dt)

        s1 = {
            "language_model.layers.0.w": mk((8, 16), mx.float16, 1),
            "language_model.layers.0.b": mk((8, 16), mx.bfloat16, 2),
            "language_model.layers.0.q": mk((8, 4), mx.uint32, 3),
            "mtp.fc.weight": mk((4, 4), mx.bfloat16, 4),
        }
        s2 = {
            "language_model.layers.1.w": mk((8, 16), mx.bfloat16, 5),
            "language_model.layers.1.q": mk((8, 4), mx.uint32, 6),
            "mtp.norm.weight": mk((4,), mx.float16, 7),
            "vision_tower.blocks.0.w": mk((16, 16), mx.bfloat16, 8),
            "vision_tower.blocks.0.q": mk((16, 4), mx.uint32, 9),
        }
        f1, f2 = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
        mx.save_safetensors(os.path.join(tmp, f1), s1, metadata={"format": "mlx"})
        mx.save_safetensors(os.path.join(tmp, f2), s2, metadata={"format": "mlx"})
        wm = {k: f1 for k in s1} | {k: f2 for k in s2}
        total = sum(v.nbytes for v in s1.values()) + sum(v.nbytes for v in s2.values())
        write_json(os.path.join(tmp, "model.safetensors.index.json"),
                   {"metadata": {"total_size": total}, "weight_map": wm})
        write_json(os.path.join(tmp, "config.json"),
                   {"model_type": "qwen4_exp", "image_token_id": 7,
                    "vision_config": {"depth": 2}, "text_config": {}})

        p1, p2 = os.path.join(tmp, f1), os.path.join(tmp, f2)
        cfgp = os.path.join(tmp, "config.json")
        idxp = os.path.join(tmp, "model.safetensors.index.json")
        h1, h2, hc, hi = _sha(p1), _sha(p2), _sha(cfgp), _sha(idxp)
        before1 = _raw_tensors(p1)
        before2 = _raw_tensors(p2)

        # dry run: nothing changes
        r = strip(tmp, dry_run=True, log=lambda m: print("  [dry]", m))
        assert r["count"] == 2, r
        assert (_sha(p1), _sha(p2), _sha(cfgp), _sha(idxp)) == (h1, h2, hc, hi), \
            "dry-run modified files"
        assert not os.path.exists(cfgp + ".orig")

        # real run
        r = strip(tmp, dry_run=False, log=lambda m: print("  [real]", m))
        assert r["count"] == 2 and r["bytes"] == (
            s2["vision_tower.blocks.0.w"].nbytes + s2["vision_tower.blocks.0.q"].nbytes), r
        assert _sha(p1) == h1, "shard 1 touched"
        assert os.path.exists(cfgp + ".orig")
        cfg = json.load(open(cfgp))
        assert "vision_config" not in cfg and cfg["image_token_id"] == 7
        assert json.load(open(cfgp + ".orig"))["vision_config"] == {"depth": 2}
        idx = json.load(open(idxp))
        assert not any(is_vision_key(k) for k in idx["weight_map"])
        assert set(idx["weight_map"]) == {k for k in wm if not is_vision_key(k)}
        assert idx["metadata"]["total_size"] == total - r["bytes"]
        after2 = _raw_tensors(p2)
        assert not any(is_vision_key(k) for k in after2)
        for k, v in after2.items():
            assert before2[k] == v, f"{k} not bitwise identical"
        assert {k for k in before2 if not is_vision_key(k)} == set(after2)
        for k, v in _raw_tensors(p1).items():
            assert before1[k] == v
        dts = {k: v[0] for k, v in after2.items()}
        assert dts["language_model.layers.1.w"] == "BF16"
        assert dts["language_model.layers.1.q"] == "U32"
        assert dts["mtp.norm.weight"] == "F16"
        assert any(k.startswith("mtp.") for k in after2)
        assert not [f for f in os.listdir(tmp) if f.endswith(".tmp")]

        # idempotent second run
        r = strip(tmp, dry_run=False, log=lambda m: print("  [again]", m))
        assert r["count"] == 0
        print("SELF-TEST PASSED")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-dir")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args(argv)
    if a.self_test:
        return self_test()
    if not a.model_dir:
        ap.error("--model-dir is required unless --self-test")
    strip(a.model_dir, dry_run=a.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
