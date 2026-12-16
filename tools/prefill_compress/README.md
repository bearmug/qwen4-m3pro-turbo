# Track C: cold-prefill compression

From the repository root, run the offline checks (Python 3.9+, no dependencies):

```sh
python3 -m unittest discover -s tools/prefill_compress
python3 tools/prefill_compress/bench_real_repo_16k_32k.py --selftest
```

`dep_compressor.py` accepts ordered `Document(path, text)` inputs. `compress`
returns ordered chunks with path, per-path index, and source line range. Use
`render_chunks` to format the selected context. Use `mode="bm25"` for lexical
retrieval or `mode="dep_closure"` (default) for BM25 seeding, two rounds of
symbol/entity expansion, and lexical backfill. `max_chunks` overrides
`target_ratio` (default 0.25). The budget is a chunk count, not an exact token
cap. Symbol analysis is heuristic: it does not resolve dynamic dispatch,
overloads, or preprocessor branches the way a compiler would.

`real_repo_cases.py` defines 12 Python and 12 C++/ObjC++/Metal questions.
Corpus packs specify complete files or fixed source windows; each prompt mixes
these with seeded, same-repository distractors. The separate evidence labels are
literal source anchors mapped to chunk IDs after chunking. Retention is the
percentage of queries for which **all** labeled chunks survive. Both sizes use
character targets (64K and 128K) as an offline token proxy; the live report
records actual server prompt-token counts. The offline timing gate measures
per-query CPU time for splitting, scoring, selection, and rendering, not corpus
construction or model time.

When ready to run against a compatible SSE server:

```sh
python3 tools/prefill_compress/bench_real_repo_16k_32k.py --live \
  --base-url http://127.0.0.1:8000 --lengths 16k,32k \
  --out results/v4_trackc_real_repo_cold_prefill.json
```

Add `--dep-q8` for an exploratory eighth-budget run at 32K. All requests use a
unique nonce and `X-oMLX-Cache-Store: off`. Missing or nonzero cached-token usage
aborts the run. `server_ttft_ms` uses native usage telemetry when available and
otherwise identifies the client-observed SSE fallback. End-to-end cold TTFT is
measured from before compression and request encoding to the first streamed
content or reasoning token. The headline GO applies to `dep_q4` and requires
at least 95% evidence retention, no full-correct regressions, and at least 3.0×
median end-to-end speedup at **both** sizes. Offline retention is not a proxy
for answer accuracy or live speedup.
