#!/usr/bin/env python3
"""Track 2A Q4PC0001 audit and CPU recurrent-state codec experiment (no model needed)."""
import argparse
from collections import Counter, defaultdict
import ctypes as ct
import ctypes.util
import json
from pathlib import Path
import platform
import struct
import sys
from time import perf_counter
import zlib

import numpy as np

HEADER = struct.Struct('<8sIIQ4I2qiI3Q')  # src/prefix_cache_disk.cpp:28-48
PARENTS = {9954: None, 10201: 9954, 10204: 9954, 10206: 9954, 10207: 9954,
           10352: 10201, 10357: 10206}
H, D = 30 * 32, 128
RAW = H * D * D * 4
EPS = 1e-3


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read_snapshot(path):
    # Writer::vec[s] and DiskPrefixCache::save, prefix_cache_disk.cpp:172-181,471-486.
    size = path.stat().st_size
    with path.open('rb') as f:
        magic, version, header, fp, n, mtp, cur, ple, _, _, _, flags, th, payload, ph = HEADER.unpack(f.read(HEADER.size))
        require((magic, version, header) == (b'Q4PC0001', 1, 88) and payload + header == size, path)
        require(path.name == f'{fp:016x}_{n}_{th:016x}.q4pc' and n in PARENTS, path)
        require(flags & ~3 == 0 and cur <= 1 and ple <= 1, path)
        toks = np.fromfile(f, '<i4', n)
        require(struct.unpack('<II', f.read(8)) == (n, 0), 'position')
        data = {'tokens': 4 * n}
        counts = {}
        rec = []

        def u64():
            return struct.unpack('<Q', f.read(8))[0]

        def vector(name, width, nested=False):
            outer = u64() if nested else 1
            require(not nested or outer == 40, name)
            lengths = []
            for _ in range(outer):
                k = u64()
                require(k * width <= size - f.tell(), name)
                lengths.append(k)
                if name == 'gdn_rec' and k:
                    rec.append(np.fromfile(f, '<f4', k))
                else:
                    f.seek(k * width, 1)
            counts[name] = lengths
            data[name] = sum(lengths) * width

        for name in ('logits', 'last_h', 'ple_conv'):
            vector(name, 4)
        for name, width in [('gdn_conv', 4), ('gdn_rec', 4), ('ikc', 2), ('bkeys', 2),
                            ('kc', 2), ('vc', 2), ('ipos', 4)]:
            vector(name, width, True)
        for name in ('mtp_kc', 'mtp_vc', 'mtp_ikc', 'mtp_bkeys'):
            vector(name, 4 if name in ('mtp_kc', 'mtp_vc') else 2)
        q8 = bool(flags & 1)
        if q8:
            for name in ('kc8', 'vc8', 'kcs', 'vcs'):
                vector(name, 1 if name.endswith('8') else 2, True)
        ctx = u64() if flags & 2 else 0
        if flags & 2:
            vector('dflash_kc', 2)
            vector('dflash_vc', 2)
            require(ctx == n and data['dflash_kc'] == data['dflash_vc'] == 5 * 2 * min(ctx, 2048) * 128 * 2, 'DFlash ring')
        overhead = 8 + sum(8 * (len(v) + (len(v) > 1)) for v in counts.values()) + (8 if flags & 2 else 0)
        require(f.tell() == size and sum(data.values()) + overhead == payload, 'payload accounting')

    layers = [i for i, k in enumerate(counts['gdn_rec']) if k]
    require(len(layers) == 30, 'GDN layers')
    # src/engine.mm:5730-5772,5816-5824
    qsa = dict(kc=0 if q8 else 512*n, vc=0 if q8 else 512*n, ikc=128*n, bkeys=128*(n//4), ipos=n)
    if q8:
        qsa.update(kc8=512*n, vc8=512*n, kcs=8*n, vcs=8*n)
    for i in range(40):
        gdn = i in layers
        require(counts['gdn_rec'][i] == gdn * 32 * D * D and counts['gdn_conv'][i] == gdn * 3 * 8192, 'GDN shape')
        require(all(counts[k][i] == (0 if gdn else v) for k, v in qsa.items()), 'QSA shape')
    state = np.concatenate(rec).reshape(H, D, D)
    require(np.isfinite(state).all() and (np.abs(state).max((1, 2)) > 0).all(), 'invalid state')
    audit = dict(file=path.name, file_bytes=size, header_bytes=header, payload_bytes=payload,
                 model_fingerprint=f'{fp:016x}', header_payload_hash=f'{ph:016x}', flags=flags,
                 mtp_offset=mtp, dflash_ctx_len=ctx, dflash_window_tokens=min(ctx, 2048),
                 scalar_and_length_bytes=overhead, vector_bytes=data, gdn_model_layers=layers,
                 qsa_kv_bytes=sum(data[k] for k in qsa if k not in ('ikc', 'bkeys', 'ipos')),
                 qsa_total_bytes=sum(data[k] for k in qsa))
    return n, toks, state, audit


def zstd_backend():
    try:
        import zstandard as zs
    except ImportError:
        # macOS Homebrew may only expose the native library. Use single-shot calls,
        # not a subprocess: no disk or pipe time in the benchmark.
        path = ctypes.util.find_library('zstd') or '/opt/homebrew/lib/libzstd.dylib'
        try:
            lib = ct.CDLL(path)
        except OSError:
            return None
        size, ptr = ct.c_size_t, ct.c_void_p
        lib.ZSTD_compressBound.argtypes = [size]
        lib.ZSTD_compressBound.restype = size
        lib.ZSTD_compress.argtypes = [ptr, size, ptr, size, ct.c_int]
        lib.ZSTD_decompress.argtypes = [ptr, size, ptr, size]
        lib.ZSTD_compress.restype = lib.ZSTD_decompress.restype = size
        lib.ZSTD_versionString.restype = ct.c_char_p

        def compress(buf):
            dst = np.empty(lib.ZSTD_compressBound(buf.nbytes), 'u1')
            n = lib.ZSTD_compress(dst.ctypes.data, dst.size, buf.ctypes.data, buf.nbytes, 3)
            require(n <= dst.size, 'zstd compression')
            return dst[:n].tobytes()

        def decompress(buf, length):
            dst = np.empty(length, 'u1')
            require(lib.ZSTD_decompress(dst.ctypes.data, length, buf, len(buf)) == length, 'zstd decompression')
            return dst

        return 'libzstd ' + lib.ZSTD_versionString().decode(), compress, decompress
    return ('zstandard ' + zs.__version__, zs.ZstdCompressor(level=3).compress,
            lambda buf, _: zs.ZstdDecompressor().decompress(buf))


def bf16(x):
    bits = x.view('u4')
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype('u2')


def expand(b):
    return (b.astype('u4') << 16).view('f4')


def planes(x):
    return x.view('u1').reshape(-1, x.itemsize).T.copy().ravel()


def join_planes(buf, dtype):
    return buf.reshape(np.dtype(dtype).itemsize, -1).T.copy().view(dtype).ravel()


def pack(x, p, mode):
    if mode == 'raw':
        return x.view('u1')
    if mode == 'planes':
        return planes(x)
    if mode == 'parent_xor_planes':
        return planes(x.view('u4') ^ p.view('u4'))
    base = bf16(x)
    xor = x.view('u4') ^ expand(base).view('u4')
    return np.concatenate([planes(base), planes(xor)])


def unpack(buf, p, mode):
    b = np.frombuffer(buf, 'u1')
    if mode == 'raw':
        return b.view('u4')
    if mode == 'planes':
        return join_planes(b, 'u4')
    if mode == 'parent_xor_planes':
        return join_planes(b, 'u4') ^ p.view('u4')
    base = expand(join_planes(b[:RAW//2], 'u2'))
    return base.view('u4') ^ join_planes(b[RAW//2:], 'u4')


def lossless(x, p, backends):
    x = x.ravel()
    p = None if p is None else p.ravel()
    result = {}
    for mode in ('raw', 'planes', 'parent_xor_planes', 'bf16_xor_planes'):
        if p is None and mode == 'parent_xor_planes':
            continue
        for name, (compress, decompress) in backends.items():
            start = perf_counter()
            payload = compress(pack(x, p, mode))
            mid = perf_counter()
            bits = unpack(decompress(payload, RAW * 3//2 if mode == 'bf16_xor_planes' else RAW), p, mode)
            end = perf_counter()
            require(np.array_equal(bits, x.view('u4')), f'{mode}/{name} round trip')
            result[mode + '/' + name] = dict(bytes=len(payload), ratio=RAW/len(payload), bit_exact=True,
                encode_s=mid-start, decode_s=end-mid, encode_MB_s=RAW/1e6/(mid-start), decode_MB_s=RAW/1e6/(end-mid))
            del bits, payload
    return result


def entropy(x):
    out = []
    for plane in planes(x).reshape(4, -1):
        prob = np.bincount(plane) / plane.size
        prob = prob[prob > 0]
        out.append(float(-prob @ np.log2(prob)))
    return out


def stats(x):
    lo, med, p95, hi = np.percentile(x, [0, 50, 95, 100])
    return dict(min=float(lo), median=float(med), p95=float(p95), max=float(hi), mean=float(np.mean(x)))


def dot(x, y):
    return np.einsum('ijk,ijk->i', x, y, dtype='f8')


def metrics(x, y):
    diff = np.subtract(x, y, dtype='f8')
    xx, yy = dot(x, x), dot(y, y)
    cos = dot(x, y) / np.sqrt(xx * np.where(yy > 0, yy, 1))
    return np.sqrt(dot(diff, diff) / xx), np.clip(cos, -1, 1)


def fp8(x):
    # E4M3FN: exponent bias 7; subnormal step 2^-9; finite saturation at 448.
    a = np.minimum(np.abs(x), 448.)
    e = np.maximum(np.frexp(a)[1].astype('i4') - 1, -6)
    code = ((e + 6) * 8 + np.rint(np.ldexp(a, 3-e)).astype('i4')).astype('u1')
    code |= (x.view('u4') >> 24).astype('u1') & 128
    exp = ((code >> 3) & 15).astype('i4')
    sig = (code & 7).astype('f4') + 8 * (exp > 0).astype('f4')
    value = np.ldexp(sig, np.maximum(exp, 1) - 10)
    return np.where(code >= 128, -value, value), code.nbytes


def quant(x, bits, row=False):
    limit = (1 << (bits - 1)) - 1
    scale = np.max(np.abs(x), axis=-1 if row else (1, 2), keepdims=True).astype('f4') / limit
    scale[scale == 0] = 1
    q = np.clip(np.rint(x / scale), -limit, limit).astype('i1')
    if bits == 4:
        # Offset binary, two nibbles per byte.
        q = (q + 7).astype('u1')
        packed = q[..., ::2] | (q[..., 1::2] << 4)
        q[..., ::2], q[..., 1::2] = packed & 15, packed >> 4
        q = q.astype('i1') - 7
        length = packed.nbytes
    else:
        length = q.nbytes
    return q * scale, length + scale.nbytes


def spectrum(s):
    energy = s**2
    c = energy.cumsum(axis=1)
    relative = c / np.where(c[:, -1:] > 0, c[:, -1:], 1)
    pooled = energy.sum(axis=0).cumsum()
    pooled /= pooled[-1]
    result = {}
    for target in (.99, .999, .9999):
        r = np.where(c[:, -1] > 0, (relative < target).sum(axis=1) + 1, 0)
        result[str(target)] = dict(**stats(r), pooled_rank=int(np.searchsorted(pooled, target)+1),
                                   by_head=r.tolist(), fraction_le_32=float(np.mean(r <= 32)))
    result['mean_cumulative_energy'] = relative.mean(axis=0).tolist()
    result['pooled_cumulative_energy'] = pooled.tolist()
    return result


def bins(a):
    counts = np.bincount(np.searchsorted([.01, .25, .75], np.abs(a), side='right'), minlength=4)
    return dict(counts=counts.tolist(), fractions=(counts / a.size).tolist())


def edge_stats(a, residual, x, layers):
    clipped = a.clip(0, 1)
    layer_stats = []
    for i, layer in enumerate(layers):
        v = a[i*32:(i+1)*32]
        layer_stats.append(dict(layer=layer, **bins(v), median_abs=float(np.median(np.abs(v)))))
    return dict(raw=a.tolist(), clamped=clipped.tolist(), raw_stats=stats(a), raw_spectrum=bins(a),
                clamped_spectrum=bins(clipped), by_model_layer=layer_stats,
                relative_residual=stats(np.sqrt(dot(residual, residual)/dot(x, x))))


def controlled(x, parent, layers):
    # All actual decodes are compared to the same FP32 child, including predictive modes.
    results = {}
    best_size = np.full(H, D*D*4, dtype='i8')
    best_mode = np.full(H, 'fp32', dtype=object)
    best_metrics = np.array([np.zeros(H), np.ones(H)])

    def test(name, y, length):
        err, cos = metrics(x, y)
        results[name] = (length, err, cos)
        cost = length // H
        use = (err < EPS) & (cost < best_size)
        best_size[use], best_mode[use] = cost, name
        best_metrics[:, use] = err[use], cos[use]

    def hybrid(name):
        # One byte/head identifies mode and rank; no offsets needed for sequential decoding.
        results[name] = (int(best_size.sum()) + H, *best_metrics.copy())
        return dict(sorted(Counter(best_mode).items()))

    def svd(matrix, pred=None):
        u, s, vt = np.linalg.svd(matrix.astype('f8', copy=False), full_matrices=False)
        left = (u * s[:, None, :]).astype('f2')
        right = vt.astype('f2')
        if pred is None:
            for r in (16, 32):
                a, b = left[:, :, :r], right[:, :r]
                test(f'svd{r}', a.astype('f4') @ b.astype('f4'), a.nbytes + b.nbytes)
        # Tail-energy screen, then check the *decoded* FP16 factors. Dense FP16 is
        # cheaper at r>=64. The residual's error budget is relative to the child.
        tail = np.cumsum((s[:, ::-1] ** 2), axis=1)[:, ::-1]
        ranks = (tail > (.00085 ** 2 * dot(x, x))[:, None]).sum(axis=1)
        for r in np.unique(ranks[ranks < 64]):
            idx = np.flatnonzero(ranks == r)
            cost = 2 * D * int(r) * 2 + (4 if pred is not None else 0)
            y = left[idx, :, :r].astype('f4') @ right[idx, :r].astype('f4')
            if pred is not None:
                y += pred[idx]
            err, cos = metrics(x[idx], y)
            use = (err < EPS) & (cost < best_size[idx])
            chosen = idx[use]
            best_size[chosen] = cost
            best_mode[chosen] = ('R' if pred is not None else 'S') + str(r)
            best_metrics[:, chosen] = err[use], cos[use]
        return spectrum(s)

    test('bf16', expand(bf16(x)), x.size*2)
    test('fp16', x.astype('f2').astype('f4'), x.size*2)
    test('fp8_e4m3fn', *fp8(x))
    for bits, row in ((8, False), (4, False), (4, True)):
        test(f'int{bits}_' + ('row' if row else 'head'), *quant(x, bits, row))
    detail = {'S': svd(x)}
    detail['direct_modes'] = hybrid('adaptive_direct')
    if parent is not None:
        a = dot(x, parent) / dot(parent, parent)
        residual = x - a[:, None, None] * parent
        detail['alpha'] = edge_stats(a, residual, x, layers)
        alpha = a.astype('f4')
        pred = alpha[:, None, None] * parent
        for bits in (8, 4):
            y, length = quant(residual, bits)
            test(f'residual_int{bits}', pred + y, length + alpha.nbytes)
        detail['R'] = svd(residual, pred)
        detail['predictive_modes'] = hybrid('adaptive_parent')
    return detail, results


def precision_summary(rows):
    length = sum(row[0] for row in rows)
    err, cos = (np.concatenate([row[k] for row in rows]) for k in (1, 2))
    ratio = RAW * len(rows) / length
    return dict(bytes=length, ratio=ratio, heads=len(err), relative_F=stats(err), cosine=stats(cos),
                heads_below_1e_3=int((err < EPS).sum()),
                gate_4x=bool(ratio >= 4 and err.max() < EPS), gate_8x=bool(ratio >= 8 and err.max() < EPS))


def lossless_summary(rows):
    total = sum(row['bytes'] for row in rows)
    n = RAW * len(rows)
    return dict(bytes=total, files=len(rows), ratio=n/total, gate_3x=n/total >= 3,
                encode_MB_s=n/1e6/sum(row['encode_s'] for row in rows),
                decode_MB_s=n/1e6/sum(row['decode_s'] for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    require(sys.byteorder == 'little', 'little-endian CPU required')
    backends = {'zlib6': (zlib.compress, lambda b, _: zlib.decompress(b))}
    zstd = zstd_backend()
    if zstd:
        backends['zstd3'] = zstd[1:]
    report = dict(command=sys.argv, cpu=platform.machine(), python=platform.python_version(), numpy=np.__version__,
                  zlib=zlib.ZLIB_RUNTIME_VERSION, zstd=zstd[0] if zstd else None, raw_state_bytes=RAW,
                  methodology={
                      'audit': 'Header, file size, vector bounds, layouts, EOF and exact token prefixes; no payload checksum recomputation.',
                      'head_order': 'Zero-based model layers in gdn_model_layers order, 32 consecutive heads each.',
                      'alpha': 'FP64 LS projection, not a causal forget gate. R uses raw alpha. Also clipped to [0,1].',
                      'bins': 'Absolute alpha in [0,.01), [.01,.25), [.25,.75), [.75,infinity).',
                      'svd': 'FP64; min rank per head reaching squared Frobenius energy target. Pooled uses common rank across heads.',
                      'lossless': 'One in-memory timed round trip/file incl. transforms, excluding verification. Decimal raw MB/s. Planes low to high: byte 3 sign + 7 exponent bits. BF16 RNE base and exact FP32 XOR both split in one stream.',
                      'precision': 'FP32 decoded state vs original per head, FP64 reductions. BF16 RNE, unscaled E4M3FN, symmetric signed absmax INT with FP32 scales. SVD stores FP16 U*s and Vt. Predictive codecs assume exact resident parent; FP32 alpha per predicted head.',
                      'adaptive': 'Cheapest tested passing mode/head incl. 1-byte tag, FP32 fallback. S/R + rank denote FP16 factors at first tail <=0.00085 of child norm, R0 alpha only. Parent includes direct candidates.',
                      'gate': 'Pooled raw/encoded bytes; precision requires max head error <1e-3. Predictive rows cover six children, direct rows seven states. No inference-quality claim.'})
    states, tokens, audit = {}, {}, {}
    for path in sorted(args.cache_dir.glob('*.q4pc')):
        n, toks, x, info = read_snapshot(path)
        require(n not in states, 'duplicate checkpoint')
        states[n], tokens[n], audit[n] = x, toks, info
    require(states.keys() == PARENTS.keys(), 'missing checkpoints')
    require(len({v['model_fingerprint'] for v in audit.values()}) == 1, 'mixed fingerprints')
    layers = audit[9954]['gdn_model_layers']
    report['audit'] = dict(sorted(audit.items()))
    report['checkpoints'] = {}
    all_lossless, all_precision = defaultdict(list), defaultdict(list)
    for n, p in PARENTS.items():
        require(audit[n]['gdn_model_layers'] == layers, 'layer mismatch')
        if p:
            require(np.array_equal(tokens[p], tokens[n][:p]), f'invalid edge {p}->{n}')
        print(f'{p} -> {n}: {audit[n]["file_bytes"]} bytes, measuring codecs...', flush=True)
        x, parent = states[n], states.get(p)
        loss = lossless(x, parent, backends)
        detail, precision = controlled(x, parent, layers)
        for k, row in loss.items():
            all_lossless[k].append(row)
        for k, row in precision.items():
            all_precision[k].append(row)
        report['checkpoints'][n] = dict(parent=p, delta_tokens=n-p if p else None,
            byte_plane_entropy_bits=entropy(x), lossless=loss, **detail,
            precision={k: precision_summary([v]) for k, v in precision.items()})
    branches = np.stack([np.array(row['alpha']['raw']).reshape(30, 32)
                         for row in report['checkpoints'].values() if row['parent'] == 9954])
    report['four_branch_layers'] = [dict(layer=l, **bins(v.ravel()), median_abs=float(np.median(np.abs(v))))
                                    for l, v in zip(layers, branches.transpose(1, 0, 2))]
    report['lossless'] = {k: lossless_summary(v) for k, v in all_lossless.items()}
    report['precision'] = {k: precision_summary(v) for k, v in all_precision.items()}
    print(json.dumps({k: report[k] for k in ('lossless', 'precision')}, indent=2))
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
