#!/usr/bin/env python3
"""R3 corpus: 300 long-context shared-prefix prompts (60 prefixes x 5 tasks, 1,000-1,800 tok) + 140 standalone short/medium
prompts (89 proven R2 + fresh ones). Every prompt of a prefix group starts with byte-identical chat text, tokenized through
tools/qwen4_chat_helper.py (encode_chat); the EXACT longest common token prefix is computed per group (prefix_ids/suffix_ids).

Strict gate: 0 substring / 6-word-shingle overlap against the frozen qwen4_holdout_v1.json (never reads qwen4-metal-lab code).
Constraints per long prompt: common_len >= 600, len(suffix_ids) >= 8, len(prompt_ids) <= 1820 (prompt+200 < 2048).
"""
from __future__ import annotations

import os
import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_train_prompts as P  # noqa: E402
import make_train_prompts_r2 as R2  # noqa: E402

SILICON = Path(os.environ.get("SILICON_REPO", "../silicon-in-the-loop"))
TURBO = HERE.parent.parent
HOLDOUT_CANDIDATES = [
    Path(os.environ.get("QWEN4_HOLDOUT_PATH", "./holdout_v1/qwen4_holdout_v1.json")),
    P.DEFAULT_HOLDOUT,
]
MAX_PROMPT_TOK = 1820
MIN_COMMON = 600
MIN_SUFFIX = 8
N_STANDALONE = 140


def find_holdout() -> Path | None:
    for p in HOLDOUT_CANDIDATES:
        if p.exists():
            return p
    return None


def T(tmpl: str, **kw) -> str:
    for k, v in kw.items():
        tmpl = tmpl.replace(f"<<{k}>>", str(v))
    return tmpl


# --------------------------------------------------------------------------------------------------------------
# task templates (5 per group: audit / implement / refactor / tests / structured)
# --------------------------------------------------------------------------------------------------------------
TASKS = {
    "code": [
        "Bug audit: list the five most likely bugs or unhandled edge cases around {focus}. For each give the exact location, a concrete failing input, and the one-line fix.",
        "Implement a new feature on top of this code: {feat}. Show the complete patch as a unified diff and mention any invariant it must preserve.",
        "Refactor and optimize {focus}: propose a restructuring that lowers either latency or memory, show the rewritten core function, and state what behaviour stays identical.",
        "Write targeted tests for {focus}: six focused test cases (name, setup, input, expected result) covering boundary conditions, failure paths and one concurrency or ordering hazard.",
        "Analyze the code around {focus} and answer ONLY with a JSON object having keys \"risk_level\", \"top_three_issues\" (list of {{\"where\", \"why\", \"fix\"}}) and \"suggested_next_step\".",
    ],
    "agentic": [
        "Audit the investigation so far: which conclusions are not yet supported by tool output, which numbers look inconsistent, and what edge cases could mislead us about {focus}?",
        "Continue the work: {feat}. Write the exact next tool call (name and JSON arguments) and explain in two sentences what you expect it to return.",
        "Optimize the plan: rewrite the remaining steps for {focus} so that it needs fewer tool calls and cheaper queries, and justify each dropped step.",
        "Write a verification checklist as test cases for {focus}: each case has a precondition, the tool call to run, and the assertion on its JSON output.",
        "Summarize the state as YAML with keys: status, evidence (list), open_questions (list), next_tool_call (name + args), rollback_plan. Focus on {focus}.",
    ],
    "dossier": [
        "Review this document for errors: find the inconsistencies, doubtful numbers and missing edge cases about {focus}, quoting the exact lines.",
        "Extend the document: {feat}. Write the new section in full, matching the style and units already used.",
        "Condense and restructure the document around {focus} into a one-page brief with an executive summary and a prioritized action list.",
        "Write a set of six verification questions with expected answers (including one calculation) that test whether a reader understood {focus}.",
        "Extract the key facts about {focus} into a JSON array of objects with keys \"claim\", \"evidence\", \"confidence\" (0-1) and \"follow_up\".",
    ],
}


def _tasks(kind: str, focus: str, feat: str) -> list[str]:
    return [t.format(focus=focus, feat=feat) if "{focus}" in t or "{feat}" in t else t for t in TASKS[kind]]


# --------------------------------------------------------------------------------------------------------------
# 1) real multi-file code contexts
# --------------------------------------------------------------------------------------------------------------
def _slice(root: Path, rel: str, start_line: int = 0, budget: int = 2300) -> str:
    p = root / rel
    if not p.exists():
        return ""
    lines = p.read_text(errors="replace").splitlines()
    if start_line >= len(lines):
        start_line = 0
    out, n = [], 0
    for ln in lines[start_line:]:
        ln = ln[:150]
        if n + len(ln) + 1 > budget:
            break
        out.append(ln)
        n += len(ln) + 1
    return "\n".join(out)


REAL = [  # (focus, feat, [(root, rel, start_line)...])
    ("the compiler prefilter and its safety checks", "a per-candidate wall-clock budget with a structured timeout error", [(SILICON, "src/silicon_loop/compiler.py", 0), (SILICON, "tests/test_safety_and_compiler.py", 0)]),
    ("the GPU profiler timing statistics", "a median-of-medians estimator that rejects thermally throttled runs", [(SILICON, "src/silicon_loop/profiler.py", 0), (SILICON, "tests/test_profiler_and_reward.py", 0)]),
    ("the task registry and its reference checks", "a new reduction task with an MLX reference and tolerance table", [(SILICON, "src/silicon_loop/tasks.py", 0), (SILICON, "tests/test_tasks_and_schema.py", 0)]),
    ("schema dataclass serialization", "a v2 schema field with a backward-compatible loader", [(SILICON, "src/silicon_loop/schema.py", 0), (SILICON, "src/silicon_loop/tasks.py", 60)]),
    ("the detached Colab orchestration loop", "resumable polling that survives a websocket drop mid-round", [(SILICON, "colab/run_closed_loop.py", 0), (SILICON, "colab/run_closed_loop.py", 200)]),
    ("the round driver's file handling and retries", "an atomic write-then-rename for every artifact", [(SILICON, "colab/run_closed_loop.py", 120), (SILICON, "colab/colab_grpo_train.py", 0)]),
    ("the GRPO training entry points", "gradient accumulation with a loss-scale guard", [(SILICON, "colab/colab_grpo_train.py", 0), (SILICON, "colab/colab_round0_gen.py", 0)]),
    ("compiler error classification", "classification of Metal compiler warnings into severity buckets", [(SILICON, "src/silicon_loop/compiler.py", 80), (SILICON, "src/silicon_loop/schema.py", 0)]),
    ("the MTP head interface and its use in the engine", "a debug counter for accepted draft tokens per depth", [(TURBO, "src/mtp.h", 0), (TURBO, "src/mtp.mm", 0)]),
    ("the MTP verify path", "a guard that disables drafting when acceptance drops below a threshold", [(TURBO, "src/mtp.mm", 300), (TURBO, "src/mtp.h", 0)]),
    ("the sampler implementation", "a min-p filter that is bit-identical on CPU and GPU", [(TURBO, "src/sampler.h", 0), (TURBO, "src/engine.h", 0)]),
    ("Metal context and buffer management", "a pooled buffer allocator with a high-water-mark report", [(TURBO, "src/metal_ctx.h", 0), (TURBO, "src/metal_ctx.mm", 0)]),
    ("pipeline state creation and dispatch helpers", "a pipeline cache keyed by function constants", [(TURBO, "src/metal_ctx.mm", 400), (TURBO, "src/model_config.h", 0)]),
    ("the engine's decode loop", "a per-step profiling hook that costs nothing when disabled", [(TURBO, "src/engine.mm", 1000), (TURBO, "src/engine.h", 0)]),
    ("the engine's prefill and KV handling", "chunk-size selection that adapts to prompt length", [(TURBO, "src/engine.mm", 3000), (TURBO, "src/safetensors.h", 0)]),
    ("the tokenizer and its header", "a streaming decode that never splits a UTF-8 sequence", [(TURBO, "src/tokenizer.cpp", 0), (TURBO, "src/tokenizer.h", 0)]),
    ("the HTTP server request path", "request cancellation when the client disconnects", [(TURBO, "src/server.mm", 0), (TURBO, "src/json_mini.h", 0)]),
    ("the PLE prefetch pipeline", "a bounded prefetch queue with back-pressure", [(TURBO, "src/ple_prefetch.mm", 0), (TURBO, "src/ple_prefetch.h", 0)]),
    ("the MTP PyTorch replica and the distillation loop", "evaluation that reports per-depth acceptance with confidence intervals", [(TURBO, "tools/mtp_distill/qwen4_mtp_torch.py", 400), (TURBO, "tools/mtp_distill/colab_distill_mtp.py", 0)]),
    ("the build definition and program entry point", "a build flag that compiles out the MTP path", [(TURBO, "CMakeLists.txt", 0), (TURBO, "src/main.mm", 0)]),
]


def real_groups() -> list[dict]:
    out = []
    for focus, feat, parts in REAL:
        chunks = []
        for root, rel, st in parts:
            body = _slice(root, rel, st, 2300)
            if body:
                chunks.append(f"### {root.name}/{rel} (from line {st + 1})\n```\n{body}\n```")
        if not chunks:
            continue
        ctx = "You are reviewing a real multi-file code context.\n\n" + "\n\n".join(chunks)
        out.append({"kind": "code", "category": "long_real_code", "context": ctx, "tools": None, "tasks": _tasks("code", focus, feat)})
    return out


# --------------------------------------------------------------------------------------------------------------
# 2) synthetic multi-module codebases & specs
# --------------------------------------------------------------------------------------------------------------
PY_TMPL = '''# ==== <<pkg>>/models.py ====
from __future__ import annotations
import asyncio, dataclasses, enum, random, time
from typing import Awaitable, Callable, Optional


class <<E>>State(enum.Enum):
<<states>>


@dataclasses.dataclass
class <<E>>:
<<fields>>
    state: <<E>>State = <<E>>State.<<s0>>
    attempts: int = 0
    next_at: float = 0.0


# ==== <<pkg>>/repo.py ====
class <<E>>Repo:
    """In-memory store; production swaps in Postgres with SELECT ... FOR UPDATE SKIP LOCKED."""

    def __init__(self) -> None:
        self._rows: dict[str, <<E>>] = {}
        self._lock = asyncio.Lock()

    async def put(self, item: <<E>>) -> None:
        async with self._lock:
            self._rows[item.<<key>>] = item

    async def claim(self, now: float, limit: int) -> list[<<E>>]:
        async with self._lock:
            due = [r for r in self._rows.values() if r.state is <<E>>State.<<s0>> and r.next_at <= now]
            due.sort(key=lambda r: (r.next_at, r.<<key>>))
            for r in due[:limit]:
                r.state = <<E>>State.<<s1>>
            return due[:limit]

    async def release(self, item: <<E>>) -> None:
        async with self._lock:
            self._rows[item.<<key>>] = item


# ==== <<pkg>>/policy.py ====
BASE_DELAY = <<base>>
MAX_ATTEMPTS = <<maxatt>>
CONCURRENCY = <<conc>>


def backoff(attempts: int) -> float:
    return BASE_DELAY * (2 ** attempts) * random.uniform(0.5, 1.5)


<<rule>>


# ==== <<pkg>>/service.py ====
class <<E>>Service:
    def __init__(self, repo: <<E>>Repo, handler: Callable[[<<E>>], Awaitable[bool]], clock=time.monotonic) -> None:
        self.repo, self.handler, self.clock = repo, handler, clock
        self._sem = asyncio.Semaphore(CONCURRENCY)

    async def _one(self, item: <<E>>) -> None:
        async with self._sem:
            try:
                ok = await asyncio.wait_for(self.handler(item), timeout=<<timeout>>)
            except asyncio.TimeoutError:
                ok = False
            item.attempts += 1
            if ok:
                item.state = <<E>>State.<<s2>>
            elif item.attempts >= MAX_ATTEMPTS:
                item.state = <<E>>State.<<s3>>
            else:
                item.state = <<E>>State.<<s0>>
                item.next_at = self.clock() + backoff(item.attempts)
        await self.repo.release(item)

    async def tick(self, limit: int = 50) -> int:
        batch = await self.repo.claim(self.clock(), limit)
        await asyncio.gather(*(self._one(b) for b in batch))
        return len(batch)

    async def run_forever(self, idle: float = 0.2) -> None:
        while True:
            if await self.tick() == 0:
                await asyncio.sleep(idle)


# ==== operations notes ====
<<notes>>
'''

PY_SPECS = [
    dict(pkg="ledger", E="Posting", key="posting_id", fields=[("posting_id", "str"), ("account", "str"), ("amount_minor", "int"), ("currency", "str")],
         states=["PENDING", "CLAIMED", "POSTED", "DEAD"], base=0.25, maxatt=6, conc=16, timeout=4.0,
         rule='def is_balanced(legs: list[Posting]) -> bool:\n    """Double-entry check: signed minor units per currency must net to zero."""\n    net: dict[str, int] = {}\n    for p in legs:\n        net[p.currency] = net.get(p.currency, 0) + p.amount_minor\n    return all(v == 0 for v in net.values())',
         notes=["Postings are idempotent on posting_id; the downstream bank API dedupes for 24h.", "A DEAD posting pages the on-call finance engineer after 3 occurrences in 10 minutes.", "Currency exponents differ (JPY=0, KWD=3); amounts are always stored as integer minor units.", "Clock skew between workers is bounded by 200ms via chrony; next_at comparisons rely on it."]),
    dict(pkg="webhooks", E="Delivery", key="delivery_id", fields=[("delivery_id", "str"), ("endpoint", "str"), ("payload", "bytes"), ("signature", "str")],
         states=["QUEUED", "SENDING", "DELIVERED", "FAILED"], base=1.0, maxatt=8, conc=64, timeout=10.0,
         rule='def should_disable(endpoint_failures: int, window_s: float) -> bool:\n    """Circuit breaker: 20 consecutive failures within 15 minutes disables an endpoint."""\n    return endpoint_failures >= 20 and window_s <= 900',
         notes=["Signatures are HMAC-SHA256 over the raw body with a per-endpoint secret rotated every 30 days.", "Receivers must answer within 10s; any 2xx counts as delivered, 410 permanently unsubscribes.", "Ordering is NOT guaranteed across deliveries; consumers use the event timestamp header.", "The fan-out peak is 40k deliveries/min during the nightly billing run."]),
    dict(pkg="flags", E="Evaluation", key="eval_id", fields=[("eval_id", "str"), ("flag", "str"), ("user_hash", "int"), ("rollout_pct", "float")],
         states=["NEW", "RUNNING", "DONE", "ERROR"], base=0.05, maxatt=3, conc=128, timeout=0.5,
         rule='def bucket(user_hash: int, flag: str, salt: str = "v3") -> float:\n    """Stable 0..100 bucket; changing the salt reshuffles every user."""\n    return ((user_hash ^ hash(flag + salt)) % 10000) / 100.0',
         notes=["Python hash() is randomized per process unless PYTHONHASHSEED is fixed; production pins it.", "Rollouts are monotonic: raising rollout_pct must never remove a user who already has the flag.", "Evaluations are cached for 30s at the edge; a kill switch bypasses the cache.", "Targeting rules are evaluated top-down, first match wins, default is off."]),
]


def py_group(i: int, s: dict) -> dict:
    fields = "\n".join(f"    {n}: {t}" for n, t in s["fields"])
    st = s["states"]
    states = "\n".join(f"    {x} = {k + 1}" for k, x in enumerate(st))
    notes = "\n".join(f"# {n}" for n in s["notes"])
    code = T(PY_TMPL, pkg=s["pkg"], E=s["E"], key=s["key"], fields=fields, states=states, s0=st[0], s1=st[1], s2=st[2], s3=st[3],
             base=s["base"], maxatt=s["maxatt"], conc=s["conc"], timeout=s["timeout"], rule=s["rule"], notes=notes)
    return {"kind": "code", "category": "long_synth_python", "context": f"Python async service ({s['pkg']}):\n```python\n{code}```", "tools": None,
            "tasks": _tasks("code", f"the {s['E']} retry and claim logic", f"a dead-letter inspection coroutine and a pause/resume switch for the {s['pkg']} service")}


RUST_MPSC = '''// ==== <<name>>/src/lib.rs ====
use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicUsize, Ordering};

#[repr(align(64))]
struct Padded<T>(T);

struct Slot<T> {
    seq: AtomicUsize,
    val: UnsafeCell<MaybeUninit<T>>,
}

/// Bounded multi-producer queue (Vyukov style); capacity is a power of two.
pub struct <<name>><T> {
    buf: Box<[Slot<T>]>,
    mask: usize,
    head: Padded<AtomicUsize>,
    tail: Padded<AtomicUsize>,
}

unsafe impl<T: Send> Send for <<name>><T> {}
unsafe impl<T: Send> Sync for <<name>><T> {}

impl<T> <<name>><T> {
    pub fn with_capacity(cap: usize) -> Self {
        assert!(cap.is_power_of_two() && cap >= 2);
        let buf = (0..cap)
            .map(|i| Slot { seq: AtomicUsize::new(i), val: UnsafeCell::new(MaybeUninit::uninit()) })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self { buf, mask: cap - 1, head: Padded(AtomicUsize::new(0)), tail: Padded(AtomicUsize::new(0)) }
    }

    pub fn push(&self, v: T) -> Result<(), T> {
        let mut pos = self.tail.0.load(Ordering::Relaxed);
        loop {
            let slot = &self.buf[pos & self.mask];
            let seq = slot.seq.load(Ordering::Acquire);
            let dif = seq as isize - pos as isize;
            if dif == 0 {
                match self.tail.0.compare_exchange_weak(pos, pos + 1, Ordering::Relaxed, Ordering::Relaxed) {
                    Ok(_) => {
                        unsafe { (*slot.val.get()).write(v) };
                        slot.seq.store(pos + 1, Ordering::Release);
                        return Ok(());
                    }
                    Err(p) => pos = p,
                }
            } else if dif < 0 {
                return Err(v); // full
            } else {
                pos = self.tail.0.load(Ordering::Relaxed);
            }
        }
    }

    pub fn pop(&self) -> Option<T> {
        let mut pos = self.head.0.load(Ordering::Relaxed);
        loop {
            let slot = &self.buf[pos & self.mask];
            let seq = slot.seq.load(Ordering::Acquire);
            let dif = seq as isize - (pos + 1) as isize;
            if dif == 0 {
                match self.head.0.compare_exchange_weak(pos, pos + 1, Ordering::Relaxed, Ordering::Relaxed) {
                    Ok(_) => {
                        let v = unsafe { (*slot.val.get()).assume_init_read() };
                        slot.seq.store(pos + self.mask + 1, Ordering::Release);
                        return Some(v);
                    }
                    Err(p) => pos = p,
                }
            } else if dif < 0 {
                return None; // empty
            } else {
                pos = self.head.0.load(Ordering::Relaxed);
            }
        }
    }
}

impl<T> Drop for <<name>><T> {
    fn drop(&mut self) {
        while self.pop().is_some() {}
    }
}

// ==== <<name>>/tests/stress.rs ====
#[test]
fn <<test>>() {
    let q = std::sync::Arc::new(<<name>>::<u64>::with_capacity(<<cap>>));
    let n_prod = <<prod>>;
    let per = 100_000u64;
    let handles: Vec<_> = (0..n_prod).map(|p| {
        let q = q.clone();
        std::thread::spawn(move || {
            for i in 0..per {
                let mut v = (p as u64) << 32 | i;
                while let Err(back) = q.push(v) { v = back; std::hint::spin_loop(); }
            }
        })
    }).collect();
    let mut seen = vec![0u64; n_prod];
    let mut got = 0u64;
    while got < per * n_prod as u64 {
        if let Some(v) = q.pop() {
            let (p, i) = ((v >> 32) as usize, v & 0xffff_ffff);
            assert!(i >= seen[p], "per-producer order violated");
            seen[p] = i;
            got += 1;
        }
    }
    for h in handles { h.join().unwrap(); }
}
// NOTE: <<note>>
'''

RUST_TREIBER = '''// ==== <<name>>/src/lib.rs ====
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};

const IDX_BITS: u64 = 32;
const NIL: u32 = u32::MAX;

struct Node<T> {
    next: AtomicU64, // packed (generation << 32) | next index
    val: Option<T>,
}

/// Index-based Treiber stack over a fixed arena; the generation tag defeats ABA.
pub struct <<name>><T> {
    arena: Box<[Node<T>]>,
    top: AtomicU64,
    free: AtomicU64,
}

fn pack(gen: u32, idx: u32) -> u64 { ((gen as u64) << IDX_BITS) | idx as u64 }
fn unpack(w: u64) -> (u32, u32) { ((w >> IDX_BITS) as u32, w as u32) }

impl<T> <<name>><T> {
    pub fn new(cap: u32) -> Self {
        let arena: Vec<Node<T>> = (0..cap)
            .map(|i| Node { next: AtomicU64::new(pack(0, if i + 1 < cap { i + 1 } else { NIL })), val: None })
            .collect();
        Self { arena: arena.into_boxed_slice(), top: AtomicU64::new(pack(0, NIL)), free: AtomicU64::new(pack(0, 0)) }
    }

    fn pop_from(&self, head: &AtomicU64) -> Option<u32> {
        let mut cur = head.load(Ordering::Acquire);
        loop {
            let (gen, idx) = unpack(cur);
            if idx == NIL { return None; }
            let next = self.arena[idx as usize].next.load(Ordering::Relaxed);
            let (_, nidx) = unpack(next);
            let new = pack(gen.wrapping_add(1), nidx);
            match head.compare_exchange_weak(cur, new, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Some(idx),
                Err(c) => cur = c,
            }
        }
    }

    fn push_to(&self, head: &AtomicU64, idx: u32) {
        let mut cur = head.load(Ordering::Relaxed);
        loop {
            let (gen, top_idx) = unpack(cur);
            self.arena[idx as usize].next.store(pack(0, top_idx), Ordering::Relaxed);
            let new = pack(gen.wrapping_add(1), idx);
            match head.compare_exchange_weak(cur, new, Ordering::Release, Ordering::Relaxed) {
                Ok(_) => return,
                Err(c) => cur = c,
            }
        }
    }

    pub fn push(&self, v: T) -> Result<(), T> {
        match self.pop_from(&self.free) {
            None => Err(v),
            Some(i) => {
                let node = &self.arena[i as usize] as *const Node<T> as *mut Node<T>;
                unsafe { ptr::write(&mut (*node).val, Some(v)); }
                self.push_to(&self.top, i);
                Ok(())
            }
        }
    }

    pub fn pop(&self) -> Option<T> {
        let i = self.pop_from(&self.top)?;
        let node = &self.arena[i as usize] as *const Node<T> as *mut Node<T>;
        let v = unsafe { (*node).val.take() };
        self.push_to(&self.free, i);
        v
    }
}

// ==== <<name>>/benches/contention.rs ====
fn bench(threads: usize, ops: usize) -> f64 {
    let s = std::sync::Arc::new(<<name>>::<u64>::new(<<cap>>));
    let t0 = std::time::Instant::now();
    let hs: Vec<_> = (0..threads).map(|t| {
        let s = s.clone();
        std::thread::spawn(move || for i in 0..ops { let _ = s.push((t * ops + i) as u64); let _ = s.pop(); })
    }).collect();
    for h in hs { h.join().unwrap(); }
    (threads * ops * 2) as f64 / t0.elapsed().as_secs_f64()
}
// NOTE: <<note>>
'''

RUST_SPECS = [
    dict(tmpl=RUST_MPSC, name="SeqRing", test="mpsc_order_is_preserved_per_producer", cap=1024, prod=4,
         note="push uses Relaxed on tail CAS and relies on the slot sequence number for publication; the consumer side is intentionally multi-consumer safe as well."),
    dict(tmpl=RUST_TREIBER, name="ArenaStack", cap=4096,
         note="values are written through a raw pointer while the node is exclusively owned by the popper from the free list; generation wraps after 2^32 operations."),
]


def rust_group(i: int, s: dict) -> dict:
    code = T(s["tmpl"], **{k: v for k, v in s.items() if k != "tmpl"})
    return {"kind": "code", "category": "long_synth_rust", "context": f"Rust lock-free data structure:\n```rust\n{code}```", "tools": None,
            "tasks": _tasks("code", f"the memory orderings and ABA handling in {s['name']}", f"a try_push_batch method on {s['name']} that amortizes atomic operations")}


GO_TMPL = '''// ==== api/<<svc>>.proto ====
syntax = "proto3";
package <<svc>>.v1;

service <<S>>Service {
  rpc <<rpc1>>(<<rpc1>>Request) returns (<<rpc1>>Response);
  rpc <<rpc2>>(<<rpc2>>Request) returns (<<rpc2>>Response);
  rpc Watch<<S>>(Watch<<S>>Request) returns (stream <<S>>Event);
}

message <<rpc1>>Request { string idempotency_key = 1; <<f1>> }
message <<rpc1>>Response { string id = 1; int64 expires_unix = 2; }
message <<rpc2>>Request { string id = 1; <<f2>> }
message <<rpc2>>Response { bool ok = 1; }

// ==== internal/<<svc>>/server.go ====
package <<svc>>

import (
	"context"
	"sync"
	"time"

	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
)

type entry struct {
	id      string
	expires time.Time
	state   int
}

type Server struct {
	mu      sync.Mutex
	byKey   map[string]*entry
	byID    map[string]*entry
	ttl     time.Duration
	now     func() time.Time
	watchers []chan Event
}

func NewServer(ttl time.Duration) *Server {
	return &Server{byKey: map[string]*entry{}, byID: map[string]*entry{}, ttl: ttl, now: time.Now}
}

func (s *Server) <<rpc1>>(ctx context.Context, req *<<rpc1>>Request) (*<<rpc1>>Response, error) {
	if req.IdempotencyKey == "" {
		return nil, status.Error(codes.InvalidArgument, "idempotency_key required")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if e, ok := s.byKey[req.IdempotencyKey]; ok {
		return &<<rpc1>>Response{Id: e.id, ExpiresUnix: e.expires.Unix()}, nil
	}
<<check>>
	e := &entry{id: newID(), expires: s.now().Add(s.ttl)}
	s.byKey[req.IdempotencyKey] = e
	s.byID[e.id] = e
	s.broadcast(Event{Id: e.id, Kind: "created"})
	return &<<rpc1>>Response{Id: e.id, ExpiresUnix: e.expires.Unix()}, nil
}

func (s *Server) <<rpc2>>(ctx context.Context, req *<<rpc2>>Request) (*<<rpc2>>Response, error) {
	s.mu.Lock()
	e, ok := s.byID[req.Id]
	s.mu.Unlock()
	if !ok {
		return nil, status.Error(codes.NotFound, "unknown id")
	}
	if s.now().After(e.expires) {
		return nil, status.Error(codes.FailedPrecondition, "expired")
	}
	e.state = 2
	s.broadcast(Event{Id: e.id, Kind: "<<kind2>>"})
	return &<<rpc2>>Response{Ok: true}, nil
}

func (s *Server) broadcast(ev Event) {
	for _, w := range s.watchers {
		select {
		case w <- ev:
		default: // slow watcher: drop
		}
	}
}

// ==== internal/<<svc>>/interceptor.go ====
func Metrics(m *Registry) grpc.UnaryServerInterceptor {
	return func(ctx context.Context, req any, info *grpc.UnaryServerInfo, h grpc.UnaryHandler) (any, error) {
		t0 := time.Now()
		resp, err := h(ctx, req)
		m.Observe(info.FullMethod, status.Code(err), time.Since(t0))
		return resp, err
	}
}
// NOTE: <<note>>
'''

GO_SPECS = [
    dict(svc="inventory", S="Inventory", rpc1="Reserve", rpc2="Commit", kind2="committed", f1="string sku = 2; int32 qty = 3;", f2="string order_ref = 2;",
         check='	if s.stockFor(req.Sku) < int(req.Qty) {\n		return nil, status.Error(codes.ResourceExhausted, "insufficient stock")\n	}',
         note="stockFor reads a separate map guarded by the same mutex; reservations are not decremented until Commit."),
    dict(svc="pricing", S="Pricing", rpc1="Quote", rpc2="Accept", kind2="accepted", f1="string currency = 2; repeated string line_items = 3;", f2="string payer = 2;",
         check='	if len(req.LineItems) == 0 || len(req.LineItems) > 200 {\n		return nil, status.Error(codes.InvalidArgument, "line_items out of range")\n	}',
         note="quotes expire after ttl; Accept after expiry must fail, and clock comes from s.now for tests."),
    dict(svc="notify", S="Notify", rpc1="Subscribe", rpc2="Ack", kind2="acked", f1="string channel = 2; string address = 3;", f2="string delivery = 2;",
         check='	if !validChannel(req.Channel) {\n		return nil, status.Error(codes.InvalidArgument, "unknown channel")\n	}',
         note="the watcher fan-out drops events for slow consumers; clients must resync with a full list on reconnect."),
]


def go_group(i: int, s: dict) -> dict:
    code = T(GO_TMPL, **s)
    return {"kind": "code", "category": "long_synth_go", "context": f"Go gRPC microservice ({s['svc']}):\n```go\n{code}```", "tools": None,
            "tasks": _tasks("code", f"the {s['rpc1']} idempotency and locking in the {s['svc']} service", f"a persistent store behind the {s['svc']} server with write-ahead logging and TTL cleanup")}


TS_TMPL = '''// ==== src/<<mod>>/types.ts ====
export type <<Item>> = { id: string; <<itemfields>> };

export type State = {
  items: Record<string, <<Item>>>;
  order: string[];
  pending: Record<string, number>; // optimistic op counters per id
  history: State[];
  error?: string;
};

export type Action =
<<actions>>;

// ==== src/<<mod>>/reducer.ts ====
import { Action, State } from "./types";

export const initial: State = { items: {}, order: [], pending: {}, history: [] };

const MAX_HISTORY = <<hist>>;

export function reducer(state: State, a: Action): State {
  switch (a.type) {
<<cases>>
    case "undo": {
      const prev = state.history[state.history.length - 1];
      return prev ? { ...prev, history: state.history.slice(0, -1) } : state;
    }
    default:
      return state;
  }
}

function snapshot(s: State): State[] {
  const { history, ...rest } = s;
  return [...history, { ...rest, history: [] } as State].slice(-MAX_HISTORY);
}

// ==== src/<<mod>>/useStore.tsx ====
import { useEffect, useReducer, useRef } from "react";

export function useStore(api: { sync(items: unknown): Promise<void> }) {
  const [state, dispatch] = useReducer(reducer, initial);
  const timer = useRef<ReturnType<typeof setTimeout>>();
  useEffect(() => {
    clearTimeout(timer.current);
    timer.current = setTimeout(() => {
      api.sync(state.items).catch((e) => dispatch({ type: "fail", message: String(e) }));
    }, <<debounce>>);
    return () => clearTimeout(timer.current);
  }, [state.items]);
  return { state, dispatch };
}

export const selectVisible = (s: State) => s.order.map((id) => s.items[id]).filter((x) => <<pred>>);
// NOTE: <<note>>
'''

TS_SPECS = [
    dict(mod="cart", Item="CartLine", itemfields="sku: string; qty: number; unitCents: number", hist=20, debounce=400,
         actions=['  | { type: "add"; line: CartLine }', '  | { type: "setQty"; id: string; qty: number }', '  | { type: "remove"; id: string }', '  | { type: "fail"; message: string }', '  | { type: "undo" }'],
         cases=['    case "add": {\n      const ex = state.items[a.line.id];\n      const line = ex ? { ...ex, qty: ex.qty + a.line.qty } : a.line;\n      return { ...state, history: snapshot(state), items: { ...state.items, [line.id]: line }, order: ex ? state.order : [...state.order, line.id] };\n    }',
                '    case "setQty":\n      return { ...state, history: snapshot(state), items: { ...state.items, [a.id]: { ...state.items[a.id], qty: a.qty } } };',
                '    case "remove": {\n      const { [a.id]: _, ...rest } = state.items;\n      return { ...state, history: snapshot(state), items: rest, order: state.order.filter((x) => x !== a.id) };\n    }',
                '    case "fail":\n      return { ...state, error: a.message };'],
         pred="x.qty > 0", note="quantities arrive as floats from the barcode scanner widget; unitCents is trusted from the server."),
    dict(mod="todos", Item="Todo", itemfields="title: string; done: boolean; rev: number", hist=50, debounce=250,
         actions=['  | { type: "create"; todo: Todo }', '  | { type: "toggle"; id: string }', '  | { type: "rename"; id: string; title: string }', '  | { type: "fail"; message: string }', '  | { type: "undo" }'],
         cases=['    case "create":\n      return { ...state, history: snapshot(state), items: { ...state.items, [a.todo.id]: a.todo }, order: [a.todo.id, ...state.order] };',
                '    case "toggle": {\n      const t = state.items[a.id];\n      return { ...state, history: snapshot(state), items: { ...state.items, [a.id]: { ...t, done: !t.done, rev: t.rev + 1 } } };\n    }',
                '    case "rename":\n      return { ...state, history: snapshot(state), items: { ...state.items, [a.id]: { ...state.items[a.id], title: a.title } } };',
                '    case "fail":\n      return { ...state, error: a.message };'],
         pred="!x.done", note="rev is meant to be a server-side optimistic-lock counter, but the client also increments it on toggle."),
    dict(mod="wizard", Item="Step", itemfields="label: string; valid: boolean; skippable: boolean", hist=10, debounce=600,
         actions=['  | { type: "enter"; step: Step }', '  | { type: "validate"; id: string; valid: boolean }', '  | { type: "skip"; id: string }', '  | { type: "fail"; message: string }', '  | { type: "undo" }'],
         cases=['    case "enter":\n      return { ...state, history: snapshot(state), items: { ...state.items, [a.step.id]: a.step }, order: [...state.order, a.step.id] };',
                '    case "validate":\n      return { ...state, items: { ...state.items, [a.id]: { ...state.items[a.id], valid: a.valid } } };',
                '    case "skip":\n      return state.items[a.id].skippable ? { ...state, history: snapshot(state), order: state.order.filter((x) => x !== a.id) } : state;',
                '    case "fail":\n      return { ...state, error: a.message };'],
         pred="x.valid || x.skippable", note="validate does not snapshot history, so undo can resurrect an invalid step as valid."),
]


def ts_group(i: int, s: dict) -> dict:
    code = T(TS_TMPL, mod=s["mod"], Item=s["Item"], itemfields=s["itemfields"], hist=s["hist"], debounce=s["debounce"],
             actions="\n".join(s["actions"]), cases="\n".join(s["cases"]), pred=s["pred"], note=s["note"])
    return {"kind": "code", "category": "long_synth_ts", "context": f"TypeScript React state engine ({s['mod']}):\n```ts\n{code}```", "tools": None,
            "tasks": _tasks("code", f"the {s['mod']} reducer, history and sync debounce", f"server-reconciliation of optimistic updates in the {s['mod']} store")}


def sql_group(i: int, s: dict) -> dict:
    rng = random.Random(f"sql{i}")
    cols = "\n".join(f"    {n} {t}," for n, t in s["cols"])
    idx = "\n".join(s["indexes"])
    rows = rng.randint(2, 9) * 1_000_000
    plan = [
        f"Limit  (cost=48211.33..48211.58 rows=100 width=72) (actual time={rng.uniform(310, 900):.3f}..{rng.uniform(900, 990):.3f} rows=100 loops=1)",
        f"  ->  Sort  (cost=48211.33..48236.81 rows=10190 width=72) (actual time=812.4..812.6 rows=100 loops=1)",
        f"        Sort Key: {s['sortkey']}",
        f"        Sort Method: top-N heapsort  Memory: 52kB",
        f"        ->  HashAggregate  (cost=47602.10..47704.00 rows=10190 width=72) (actual time=790.1..801.3 rows=9873 loops=1)",
        f"              Group Key: {s['groupkey']}",
        f"              Batches: 1  Memory Usage: 2897kB",
        f"              ->  Seq Scan on {s['table']}  (cost=0.00..{rows / 90:.2f} rows={rows // 6} width=40) (actual time=0.031..640.7 rows={rows // 6} loops=1)",
        f"                    Filter: ({s['filter']})",
        f"                    Rows Removed by Filter: {rows - rows // 6}",
        f"Planning Time: 0.412 ms",
        f"Execution Time: {rng.uniform(800, 990):.3f} ms",
    ]
    code = (f"-- ==== schema.sql ====\nCREATE TABLE {s['table']} (\n{cols}\n    PRIMARY KEY ({s['pk']})\n);\n{idx}\n\n"
            f"-- ==== query.sql ====\n{s['query']}\n\n-- ==== EXPLAIN (ANALYZE, BUFFERS) ====\n" + "\n".join(plan) + f"\n\n-- NOTE: {s['note']}\n")
    return {"kind": "code", "category": "long_synth_sql", "context": f"PostgreSQL schema, query and EXPLAIN plan ({s['table']}, ~{rows:,} rows):\n```sql\n{code}```", "tools": None,
            "tasks": _tasks("code", f"the {s['table']} query plan and indexing", f"a partial index plus a rewritten query for the {s['table']} workload that avoids the sequential scan")}


SQL_SPECS = [
    dict(table="orders", pk="order_id", cols=[("order_id", "bigint NOT NULL"), ("customer_id", "bigint NOT NULL"), ("status", "text NOT NULL"), ("total_cents", "bigint NOT NULL"), ("placed_at", "timestamptz NOT NULL"), ("region", "text")],
         indexes=["CREATE INDEX orders_customer_idx ON orders (customer_id);", "CREATE INDEX orders_placed_idx ON orders (placed_at);"],
         query="SELECT customer_id, SUM(total_cents) AS spend, COUNT(*) AS n\nFROM orders\nWHERE status IN ('paid','shipped') AND placed_at >= now() - interval '30 days'\nGROUP BY customer_id\nORDER BY spend DESC\nLIMIT 100;",
         sortkey="(sum(total_cents)) DESC", groupkey="customer_id", filter="((status = ANY ('{paid,shipped}'::text[])) AND (placed_at >= (now() - '30 days'::interval)))",
         note="status has 6 distinct values with 85% 'delivered'; autovacuum last ran 9 days ago and n_dead_tup is 11% of the table."),
    dict(table="ledger_events", pk="event_id", cols=[("event_id", "uuid NOT NULL"), ("account_id", "bigint NOT NULL"), ("kind", "smallint NOT NULL"), ("amount_minor", "bigint NOT NULL"), ("occurred_at", "timestamptz NOT NULL"), ("payload", "jsonb")],
         indexes=["CREATE INDEX ledger_account_idx ON ledger_events (account_id, occurred_at);", "CREATE INDEX ledger_payload_gin ON ledger_events USING gin (payload);"],
         query="SELECT account_id, SUM(amount_minor) AS balance, MAX(occurred_at) AS last_seen\nFROM ledger_events\nWHERE kind IN (1,2,5) AND payload->>'region' = 'EU'\nGROUP BY account_id\nORDER BY balance DESC\nLIMIT 100;",
         sortkey="(sum(amount_minor)) DESC", groupkey="account_id", filter="((kind = ANY ('{1,2,5}'::smallint[])) AND ((payload ->> 'region'::text) = 'EU'::text))",
         note="the GIN index cannot serve the ->> equality predicate; the table is append-only and partitioned monthly in production but not in this test copy."),
]

K8S_TMPL = '''# ==== <<svc>>/deployment.yaml ====
apiVersion: apps/v1
kind: Deployment
metadata:
  name: <<svc>>
  namespace: <<ns>>
  labels: {app: <<svc>>, tier: <<tier>>}
spec:
  replicas: <<rep>>
  strategy:
    type: RollingUpdate
    rollingUpdate: {maxSurge: <<surge>>, maxUnavailable: <<unavail>>}
  selector:
    matchLabels: {app: <<svc>>}
  template:
    metadata:
      labels: {app: <<svc>>, tier: <<tier>>}
    spec:
      terminationGracePeriodSeconds: <<grace>>
      containers:
        - name: <<svc>>
          image: registry.internal/<<svc>>:<<tag>>
          ports: [{containerPort: <<port>>}]
          envFrom: [{configMapRef: {name: <<svc>>-config}}]
          resources:
            requests: {cpu: <<cpu_req>>, memory: <<mem_req>>}
            limits: {cpu: <<cpu_lim>>, memory: <<mem_lim>>}
          readinessProbe:
            httpGet: {path: /ready, port: <<port>>}
            periodSeconds: <<probe>>
            failureThreshold: 2
          livenessProbe:
            httpGet: {path: /healthz, port: <<port>>}
            initialDelaySeconds: <<initial>>
            periodSeconds: 5
            failureThreshold: 1
---
# ==== <<svc>>/hpa.yaml ====
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata: {name: <<svc>>, namespace: <<ns>>}
spec:
  scaleTargetRef: {apiVersion: apps/v1, kind: Deployment, name: <<svc>>}
  minReplicas: <<minr>>
  maxReplicas: <<maxr>>
  metrics:
    - type: Resource
      resource: {name: cpu, target: {type: Utilization, averageUtilization: <<util>>}}
---
# ==== <<svc>>/pdb.yaml ====
apiVersion: policy/v1
kind: PodDisruptionBudget
metadata: {name: <<svc>>, namespace: <<ns>>}
spec:
  minAvailable: <<pdb>>
  selector: {matchLabels: {app: <<svc>>}}
---
# ==== <<svc>>/networkpolicy.yaml ====
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata: {name: <<svc>>-ingress, namespace: <<ns>>}
spec:
  podSelector: {matchLabels: {app: <<svc>>}}
  policyTypes: [Ingress]
  ingress:
    - from:
        - namespaceSelector: {matchLabels: {name: <<from_ns>>}}
      ports: [{port: <<port>>}]
---
# ==== <<svc>>/configmap.yaml ====
apiVersion: v1
kind: ConfigMap
metadata: {name: <<svc>>-config, namespace: <<ns>>}
data:
<<cfg>>
# NOTE: <<note>>
'''

K8S_SPECS = [
    dict(svc="checkout-api", ns="shop", tier="backend", rep=3, surge="25%", unavail="25%", grace=5, tag="2024.11.3", port=8080, cpu_req="500m", mem_req="512Mi", cpu_lim="500m", mem_lim="768Mi", probe=30, initial=1, minr=3, maxr=30, util=85, pdb=3, from_ns="edge",
         cfg='  DB_POOL_MAX: "200"\n  REQUEST_TIMEOUT_MS: "30000"\n  JVM_OPTS: "-Xmx1g -XX:+UseG1GC"\n  PAYMENT_URL: "http://payments.shop.svc:9000"', note="JVM takes ~40s to warm up; the p99 SLO is 300ms; traffic doubles within 90s at 18:00 daily."),
    dict(svc="ingest-worker", ns="data", tier="batch", rep=2, surge=1, unavail=0, grace=30, tag="latest", port=9100, cpu_req="2", mem_req="4Gi", cpu_lim="4", mem_lim="4Gi", probe=10, initial=60, minr=1, maxr=8, util=60, pdb=2, from_ns="kafka",
         cfg='  KAFKA_BROKERS: "kafka-0.kafka.data.svc:9092,kafka-1.kafka.data.svc:9092"\n  BATCH_SIZE: "5000"\n  COMMIT_INTERVAL_S: "20"\n  S3_BUCKET: "ingest-prod-eu"', note="the consumer group rebalances on every pod restart and processing is not idempotent across a rebalance."),
]


def k8s_group(i: int, s: dict) -> dict:
    code = T(K8S_TMPL, **s)
    return {"kind": "code", "category": "long_synth_k8s", "context": f"Kubernetes manifests for {s['svc']}:\n```yaml\n{code}```", "tools": None,
            "tasks": _tasks("code", f"rollout safety, probes and resource settings of {s['svc']}", f"a PriorityClass, topology spread constraints and a startupProbe for {s['svc']}")}


def synthetic_groups() -> list[dict]:
    g = [py_group(i, s) for i, s in enumerate(PY_SPECS)]
    g += [rust_group(i, s) for i, s in enumerate(RUST_SPECS)]
    g += [go_group(i, s) for i, s in enumerate(GO_SPECS)]
    g += [ts_group(i, s) for i, s in enumerate(TS_SPECS)]
    g += [sql_group(i, s) for i, s in enumerate(SQL_SPECS)]
    g += [k8s_group(i, s) for i, s in enumerate(K8S_SPECS)]
    return g  # 3+2+3+3+2+2 = 15


# --------------------------------------------------------------------------------------------------------------
# 3) agentic environments (tool schemas in `tools`, transcript in the user message)
# --------------------------------------------------------------------------------------------------------------
def _tool(spec: str) -> dict:
    name, desc, params = spec.split("|")
    props, req = {}, []
    for p in params.split(","):
        n, t = p.split(":")
        props[n] = {"type": t}
        req.append(n)
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {"type": "object", "properties": props, "required": req}}}


AGENTIC = [  # (domain, focus, feat, system, [tool specs], goal, [(tool, args, result)], log_prefix, log_msgs)
    ("incident", "the checkout latency incident", "page the database on-call with the evidence gathered so far",
     "You are an SRE assistant with read-only access to metrics, logs and deploy history.",
     ["query_metric|Query a time series|name:string,window:string,service:string", "search_logs|Search structured logs|service:string,query:string,limit:integer", "list_deploys|Recent deployments|service:string,hours:integer", "get_runbook|Fetch a runbook|slug:string", "page_oncall|Page a team|team:string,summary:string", "describe_pod|Describe a pod|namespace:string,pod:string"],
     "p99 latency of checkout-api went from 280ms to 2.4s at 14:07 UTC. Find the cause.",
     [("query_metric", {"name": "http_p99_ms", "window": "30m", "service": "checkout-api"}, {"points": [[1407, 281], [1409, 1650], [1411, 2410], [1415, 2390]], "unit": "ms"}),
      ("list_deploys", {"service": "checkout-api", "hours": 3}, {"deploys": [{"id": "d-8841", "at": "13:58", "image": "checkout-api:2024.11.3", "by": "ci"}, {"id": "d-8839", "at": "10:12", "image": "checkout-api:2024.11.2"}]}),
      ("search_logs", {"service": "checkout-api", "query": "level:ERROR", "limit": 3}, {"hits": [{"ts": "14:07:12", "msg": "HikariPool-1 - Connection is not available, request timed out after 30000ms"}, {"ts": "14:07:14", "msg": "HikariPool-1 - Connection is not available, request timed out after 30000ms"}], "total": 4812}),
      ("query_metric", {"name": "pg_active_connections", "window": "30m", "service": "orders-db"}, {"points": [[1400, 88], [1407, 197], [1411, 200]], "limit": 200})],
     "pg", ["conn pool wait", "slow query", "lock wait", "checkpoint"]),
    ("incident", "the cache stampede after the nightly flush", "propose a request-coalescing mitigation and the metric that proves it works",
     "You are an incident-response copilot. Prefer reversible actions and always cite tool output.",
     ["get_cache_stats|Redis hit ratio and evictions|cluster:string", "top_keys|Hottest keys|cluster:string,n:integer", "query_metric|Query a time series|name:string,window:string,service:string", "search_logs|Search logs|service:string,query:string,limit:integer", "set_feature_flag|Toggle a feature flag|flag:string,enabled:boolean", "get_runbook|Fetch a runbook|slug:string"],
     "After the 03:00 cache flush the product-catalog service melted down for 11 minutes. Why, and how do we prevent it?",
     [("get_cache_stats", {"cluster": "cat-redis"}, {"hit_ratio": [0.97, 0.12, 0.64, 0.95], "evictions_per_s": 0, "mem_used_gb": 41.2}),
      ("top_keys", {"cluster": "cat-redis", "n": 3}, {"keys": [{"key": "catalog:home:v7", "qps": 9200}, {"key": "catalog:cat:12", "qps": 3100}, {"key": "catalog:cat:7", "qps": 2800}]}),
      ("query_metric", {"name": "origin_qps", "window": "20m", "service": "catalog-db"}, {"points": [[300, 410], [301, 18900], [303, 22400], [308, 3100]]}),
      ("search_logs", {"service": "catalog", "query": "rebuild catalog:home", "limit": 2}, {"hits": [{"ts": "03:00:41", "msg": "rebuild catalog:home:v7 took 4.2s"}, {"ts": "03:00:41", "msg": "rebuild catalog:home:v7 took 4.4s"}], "total": 1783})],
     "redis", ["hit", "miss", "rebuild", "evict"]),
    ("incident", "the expiring certificate chain", "draft the rotation plan with the order of services to restart",
     "You are a platform security assistant with read access to certificates and the service mesh.",
     ["list_certs|List certificates with expiry|namespace:string", "describe_cert|Show a certificate chain|name:string", "mesh_status|Mesh sidecar versions|namespace:string", "search_logs|Search logs|service:string,query:string,limit:integer", "open_ticket|Open a ticket|title:string,body:string", "get_runbook|Fetch a runbook|slug:string"],
     "Monitoring says an internal TLS certificate expires within a week. Identify which services are affected.",
     [("list_certs", {"namespace": "payments"}, {"certs": [{"name": "payments-mtls", "not_after": "2024-12-14T00:00:00Z", "issuer": "internal-ca-2"}, {"name": "payments-ingress", "not_after": "2025-03-02T00:00:00Z", "issuer": "letsencrypt"}]}),
      ("describe_cert", {"name": "payments-mtls"}, {"chain": ["leaf", "internal-ca-2"], "dns": ["payments.internal", "ledger.payments.svc"], "key": "ecdsa-p256", "ca_not_after": "2024-12-20T00:00:00Z"}),
      ("mesh_status", {"namespace": "payments"}, {"sidecars": [{"pod": "ledger-6c9", "version": "1.20.2"}, {"pod": "ledger-6d1", "version": "1.18.0"}, {"pod": "gw-77a", "version": "1.20.2"}]}),
      ("search_logs", {"service": "ledger", "query": "tls handshake", "limit": 2}, {"hits": [{"ts": "09:02:11", "msg": "tls: handshake ok peer=gw-77a"}, {"ts": "09:02:19", "msg": "tls: legacy cipher negotiated peer=old-batch"}], "total": 311})],
     "tls", ["handshake", "renew", "peer", "cipher"]),
    ("analytics", "the cohort retention dip", "design the SQL that separates the paid-acquisition cohort from organic",
     "You are a product analytics assistant. You can run SQL on the warehouse and read dashboards.",
     ["run_sql|Run a read-only SQL query|sql:string,limit:integer", "list_tables|List warehouse tables|schema:string", "describe_table|Describe a table|table:string", "get_dashboard|Fetch dashboard tiles|slug:string", "create_chart|Create a chart from a query id|query_id:string,kind:string", "annotate|Add an annotation to a metric|metric:string,text:string"],
     "Week-4 retention fell from 31% to 24% for users who signed up after Oct 20. Investigate.",
     [("get_dashboard", {"slug": "retention-weekly"}, {"tiles": [{"cohort": "2024-10-13", "w4": 0.31}, {"cohort": "2024-10-20", "w4": 0.27}, {"cohort": "2024-10-27", "w4": 0.24}]}),
      ("describe_table", {"table": "analytics.users"}, {"columns": ["user_id", "signup_at", "channel", "plan", "country", "app_version"], "rows": 5412088}),
      ("run_sql", {"sql": "SELECT app_version, COUNT(*) n, AVG(w4_active) r FROM analytics.users WHERE signup_at >= '2024-10-20' GROUP BY 1 ORDER BY n DESC", "limit": 5}, {"rows": [["5.12.0", 61230, 0.21], ["5.11.4", 20988, 0.31], ["5.10.9", 5120, 0.30]]}),
      ("run_sql", {"sql": "SELECT channel, COUNT(*) n, AVG(w4_active) r FROM analytics.users WHERE signup_at >= '2024-10-20' GROUP BY 1", "limit": 5}, {"rows": [["paid_social", 48110, 0.20], ["organic", 29004, 0.30], ["referral", 10224, 0.33]]})],
     "wh", ["scan", "bytes", "slot", "cache"]),
    ("analytics", "the funnel drop at the payment step", "write the experiment readout comparing the two checkout variants",
     "You are a growth analyst assistant with warehouse access and an experiment platform API.",
     ["run_sql|Run a read-only SQL query|sql:string,limit:integer", "get_experiment|Fetch an experiment's config and results|experiment_id:string", "list_segments|List saved segments|kind:string", "power_calc|Compute sample size|baseline:number,mde:number,alpha:number", "create_chart|Create a chart|query_id:string,kind:string", "annotate|Annotate a metric|metric:string,text:string"],
     "Checkout conversion dropped 4.1 points on Android only. Was it the new payment sheet experiment?",
     [("get_experiment", {"experiment_id": "exp-2291"}, {"variants": {"control": {"n": 120331, "conv": 0.612}, "sheet_v2": {"n": 119870, "conv": 0.571}}, "started": "2024-11-04", "platform": "all"}),
      ("run_sql", {"sql": "SELECT platform, variant, COUNT(*) n, AVG(converted) c FROM exp.assign_2291 GROUP BY 1,2", "limit": 10}, {"rows": [["android", "control", 61020, 0.608], ["android", "sheet_v2", 60544, 0.531], ["ios", "control", 59311, 0.616], ["ios", "sheet_v2", 59326, 0.611]]}),
      ("power_calc", {"baseline": 0.61, "mde": 0.01, "alpha": 0.05}, {"n_per_arm": 36950}),
      ("list_segments", {"kind": "device"}, {"segments": ["android_old_webview", "android_chrome", "ios_safari", "ios_app"]})],
     "exp", ["assign", "expose", "convert", "srm"]),
    ("analytics", "the suspicious revenue spike", "specify an anomaly-detection check that would have caught this earlier",
     "You are a finance data assistant. Results must be reproducible by the SQL shown.",
     ["run_sql|Run a read-only SQL query|sql:string,limit:integer", "get_metric|Fetch a metric series|metric:string,grain:string,days:integer", "list_tables|List tables|schema:string", "compare_periods|Compare two periods|metric:string,a:string,b:string", "flag_for_review|Flag rows for finance review|table:string,predicate:string", "annotate|Annotate a metric|metric:string,text:string"],
     "Daily revenue on Nov 9 is 2.3x the trailing average. Real or a data issue?",
     [("get_metric", {"metric": "net_revenue", "grain": "day", "days": 5}, {"series": [[1105, 412000], [1106, 398500], [1107, 405200], [1108, 409900], [1109, 951300]]}),
      ("compare_periods", {"metric": "net_revenue", "a": "2024-11-09", "b": "2024-11-02"}, {"delta": 541000, "by_country": {"DE": 12000, "US": 31000, "BR": 498000}}),
      ("run_sql", {"sql": "SELECT currency, COUNT(*) n, SUM(amount) s FROM fin.payments WHERE country='BR' AND dt='2024-11-09' GROUP BY 1", "limit": 5}, {"rows": [["BRL", 9120, 51200.0], ["USD", 14, 447000.0]]}),
      ("run_sql", {"sql": "SELECT payment_id, amount, currency FROM fin.payments WHERE country='BR' AND currency='USD' AND dt='2024-11-09' ORDER BY amount DESC LIMIT 3", "limit": 3}, {"rows": [["p-98121", 98000.0, "USD"], ["p-98122", 97500.0, "USD"], ["p-98140", 96100.0, "USD"]]})],
     "fin", ["load", "fx", "dedupe", "close"]),
    ("commerce", "the refund fraud ring", "block the suspicious accounts while limiting false positives",
     "You are a trust-and-safety assistant for an online marketplace. Never take irreversible actions without confirmation.",
     ["get_order|Fetch an order|order_id:string", "list_refunds|Refunds by account|account_id:string,days:integer", "account_graph|Linked accounts by device or card|account_id:string,depth:integer", "risk_score|Score an account|account_id:string", "freeze_account|Freeze an account (reversible)|account_id:string,reason:string", "send_message|Message the case team|team:string,text:string"],
     "Refund volume for electronics tripled this week. A cluster of accounts looks coordinated.",
     [("list_refunds", {"account_id": "A-7720", "days": 14}, {"refunds": [{"order": "O-5521", "amount": 899.0, "reason": "not_received"}, {"order": "O-5588", "amount": 1249.0, "reason": "not_received"}], "count": 9}),
      ("account_graph", {"account_id": "A-7720", "depth": 2}, {"nodes": 14, "shared_devices": ["dev-3f1"], "shared_cards": ["card-88a"], "created_within_hours": 36}),
      ("risk_score", {"account_id": "A-7720"}, {"score": 0.93, "features": {"refund_ratio": 0.82, "address_reuse": 5, "account_age_days": 6}}),
      ("get_order", {"order_id": "O-5588"}, {"status": "delivered", "carrier_event": "signed_by_resident", "ship_to": "unit 4, 18 Harbor Way", "total": 1249.0})],
     "tns", ["refund", "device", "card", "score"]),
    ("commerce", "the inventory mismatch between warehouse and storefront", "reconcile the counts and propose a safe correction batch",
     "You are an operations assistant with access to the OMS, WMS and storefront catalog.",
     ["get_stock|Stock by sku and location|sku:string", "list_movements|Inventory movements|sku:string,days:integer", "storefront_qty|Quantity shown on the storefront|sku:string", "run_sql|Read-only SQL|sql:string,limit:integer", "create_adjustment|Draft a stock adjustment|sku:string,delta:integer,reason:string", "send_message|Message a team|team:string,text:string"],
     "SKU HD-4471 shows 38 in stock on the site but the warehouse reports 0 and orders are failing to pick.",
     [("storefront_qty", {"sku": "HD-4471"}, {"qty": 38, "cached_at": "2024-11-09T06:00:00Z"}),
      ("get_stock", {"sku": "HD-4471"}, {"locations": {"AMS-1": 0, "AMS-2": 0, "RTM-1": 12}, "reserved": 12}),
      ("list_movements", {"sku": "HD-4471", "days": 7}, {"movements": [{"t": "11-05", "type": "receive", "qty": 40, "loc": "AMS-1"}, {"t": "11-06", "type": "transfer_out", "qty": 40, "loc": "AMS-1"}, {"t": "11-06", "type": "transfer_in", "qty": 0, "loc": "RTM-1", "note": "scan failed"}]}),
      ("run_sql", {"sql": "SELECT status, COUNT(*) FROM wms.transfers WHERE sku='HD-4471' GROUP BY 1", "limit": 5}, {"rows": [["in_transit", 1], ["completed", 7]]})],
     "oms", ["receive", "transfer", "pick", "sync"]),
    ("commerce", "late deliveries in the northern region", "draft the customer-communication rule and credit policy for affected orders",
     "You are a logistics assistant. You can query shipments, carriers and the customer-comms system.",
     ["list_shipments|Shipments by region and status|region:string,status:string", "carrier_status|Carrier network status|carrier:string", "get_weather_alerts|Weather alerts|region:string", "estimate_credit|Estimate credit cost|affected:integer,credit_cents:integer", "send_notification|Send customer notifications|segment:string,template:string", "run_sql|Read-only SQL|sql:string,limit:integer"],
     "On-time delivery in the north fell to 71% this week. Explain and respond.",
     [("list_shipments", {"region": "north", "status": "delayed"}, {"count": 6412, "median_delay_h": 31, "top_carrier": "NordFreight"}),
      ("carrier_status", {"carrier": "NordFreight"}, {"status": "degraded", "hub_outage": "Umea sorting hub", "since": "2024-11-06T22:00Z"}),
      ("get_weather_alerts", {"region": "north"}, {"alerts": [{"type": "snow", "severity": "orange", "until": "2024-11-09"}]}),
      ("estimate_credit", {"affected": 6412, "credit_cents": 500}, {"total_cents": 3206000, "budget_remaining_cents": 5000000})],
     "ship", ["scan", "hub", "eta", "delay"]),
    ("devops", "the flaky integration test in CI", "write the quarantine policy and the bisect plan",
     "You are a CI reliability assistant with access to build history, logs and the test-flake database.",
     ["list_builds|Recent builds|pipeline:string,limit:integer", "get_test_history|Pass/fail history for a test|test:string,days:integer", "fetch_log|Fetch a build log excerpt|build_id:string,grep:string", "rerun_build|Rerun a build|build_id:string", "quarantine_test|Quarantine a test|test:string,reason:string", "git_blame|Blame a file range|path:string,start:integer,end:integer"],
     "test_order_service_roundtrip fails about 1 in 8 runs on main. Find the root cause.",
     [("get_test_history", {"test": "test_order_service_roundtrip", "days": 14}, {"runs": 412, "failures": 53, "failure_rate": 0.129, "by_runner": {"arm-large": 0.002, "x64-small": 0.24}}),
      ("fetch_log", {"build_id": "b-91822", "grep": "roundtrip"}, {"excerpt": ["FAILED test_order_service_roundtrip - asyncio.TimeoutError", "container postgres: ready after 14.8s", "test timeout configured: 10s"]}),
      ("list_builds", {"pipeline": "main", "limit": 3}, {"builds": [{"id": "b-91822", "status": "failed", "runner": "x64-small", "dur_s": 612}, {"id": "b-91821", "status": "passed", "runner": "arm-large", "dur_s": 301}]}),
      ("git_blame", {"path": "tests/conftest.py", "start": 40, "end": 48}, {"lines": [{"n": 44, "author": "mira", "msg": "reduce db wait to 10s for speed", "date": "2024-10-28"}]})],
     "ci", ["pull", "start", "ready", "teardown"]),
    ("devops", "the bad deploy that needs a rollback decision", "write the rollback-versus-forward-fix decision with the criteria checked",
     "You are a release-management assistant. Rollbacks require explicit confirmation from a human.",
     ["get_release|Release details|release_id:string", "query_metric|Query a time series|name:string,window:string,service:string", "diff_releases|Diff two releases|a:string,b:string", "list_migrations|Database migrations in a release|release_id:string", "rollback|Roll back a release (needs confirmation)|release_id:string,confirm:boolean", "post_status|Post a status update|channel:string,text:string"],
     "Release r-2417 went out 25 minutes ago and error rates are rising. Should we roll back?",
     [("query_metric", {"name": "http_5xx_ratio", "window": "60m", "service": "api-gateway"}, {"points": [[0, 0.001], [35, 0.0012], [40, 0.021], [55, 0.034]]}),
      ("diff_releases", {"a": "r-2416", "b": "r-2417"}, {"files_changed": 14, "notable": ["db/migrations/0183_add_not_null.sql", "svc/orders/handler.go", "cfg/limits.yaml"]}),
      ("list_migrations", {"release_id": "r-2417"}, {"migrations": [{"id": "0183", "sql": "ALTER TABLE orders ALTER COLUMN promo_id SET NOT NULL", "reversible": False}]}),
      ("query_metric", {"name": "orders_insert_errors", "window": "30m", "service": "orders"}, {"points": [[0, 0], [10, 412], [20, 903]], "top_error": "null value in column \"promo_id\" violates not-null constraint"})],
     "rel", ["deploy", "canary", "migrate", "health"]),
    ("devops", "the terraform drift on the production VPC", "produce the plan for importing the drifted resources without downtime",
     "You are an infrastructure assistant. Never run apply; only plan, describe and open pull requests.",
     ["terraform_plan|Run terraform plan for a stack|stack:string", "describe_resource|Describe a cloud resource|type:string,id:string", "list_changes|Console/API changes by actor|hours:integer,actor:string", "state_list|List resources in state|stack:string,prefix:string", "open_pr|Open a pull request|title:string,body:string", "get_runbook|Fetch a runbook|slug:string"],
     "terraform plan for prod-network shows 3 changes nobody authored. Explain and fix safely.",
     [("terraform_plan", {"stack": "prod-network"}, {"to_add": 0, "to_change": 2, "to_destroy": 1, "changes": ["~ aws_security_group.app ingress[2]", "~ aws_route_table.private route[1]", "- aws_nat_gateway.az3"]}),
      ("list_changes", {"hours": 72, "actor": "*"}, {"events": [{"t": "11-07 16:20", "actor": "ops-jun", "api": "AuthorizeSecurityGroupIngress", "target": "sg-0a1"}, {"t": "11-08 02:10", "actor": "autoscaler-role", "api": "ReplaceRoute", "target": "rtb-77"}]}),
      ("describe_resource", {"type": "nat_gateway", "id": "nat-0c9"}, {"state": "available", "tags": {"managed": "manual", "az": "c"}, "elastic_ip": "52.19.7.4"}),
      ("state_list", {"stack": "prod-network", "prefix": "aws_nat"}, {"resources": ["aws_nat_gateway.az1", "aws_nat_gateway.az2", "aws_nat_gateway.az3"]})],
     "tf", ["refresh", "plan", "lock", "state"]),
]


def agentic_groups() -> list[dict]:
    out = []
    for gi, (domain, focus, feat, system, tool_specs, goal, turns, lp, words) in enumerate(AGENTIC):
        rng = random.Random(f"ag{gi}")
        tools = [_tool(t) for t in tool_specs]
        lines = [f"SYSTEM: {system}", f"USER: {goal}", ""]
        for ti, (tool, args, result) in enumerate(turns):
            lines.append(f"ASSISTANT (step {ti + 1}): I will call {tool} to narrow this down.")
            lines.append(f"TOOL_CALL: {json.dumps({'name': tool, 'arguments': args})}")
            lines.append(f"TOOL_RESULT: {json.dumps(result)}")
            lines.append("")
        log = []
        t = 14 * 3600 + rng.randint(0, 3000)
        for _ in range(36):
            t += rng.randint(3, 40)
            log.append(f"{t // 3600:02d}:{t % 3600 // 60:02d}:{t % 60:02d} [{lp}-{rng.randint(1, 4)}] {rng.choice(words)} id={rng.randint(10000, 99999)} dur={rng.randint(2, 900)}ms status={rng.choice(['ok', 'ok', 'ok', 'retry', 'slow'])}")
        lines.append("RECENT RAW LOG TAIL (unfiltered):")
        lines.extend(log)
        ctx = "\n".join(lines)
        out.append({"kind": "agentic", "category": f"long_agentic_{domain}", "context": ctx, "tools": tools, "tasks": _tasks("agentic", focus, feat)})
    return out


# --------------------------------------------------------------------------------------------------------------
# 4) technical dossiers
# --------------------------------------------------------------------------------------------------------------
def _table(rng: random.Random, header: list[str], names: list[str], gen) -> str:
    rows = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    for n in names:
        rows.append("| " + " | ".join([n] + [str(x) for x in gen(rng)]) + " |")
    return "\n".join(rows)


DOSSIERS = [  # (title, focus, feat, intro paragraphs, table header, row names, row generator key)
    ("RFC-0412: Sharded Write-Ahead Log for the Metadata Service", "the shard rebalancing protocol", "an upgrade section describing a zero-downtime migration from 16 to 64 shards",
     ["Status: Draft. Authors: storage-platform. The metadata service currently serializes all writes through a single WAL, which caps throughput near 38k ops/s and makes tail latency depend on the slowest fsync.",
      "Proposal: partition the keyspace into N logical shards by consistent hashing; each shard owns a WAL segment chain and a leader lease. Cross-shard transactions use two-phase commit coordinated by the lowest shard id touched.",
      "Open questions: (1) lease duration versus clock skew (2) whether rebalancing may run during a checkpoint (3) how the client learns the shard map without a thundering herd after a leader change."],
     ["shards", "p50 ms", "p99 ms", "ops/s", "fsync/s"], [f"{n}" for n in (1, 4, 8, 16, 32, 64)], "wal"),
    ("Benchmark report: INT4 decode throughput on three Apple Silicon parts", "the bandwidth-bound decode ceiling", "a section estimating the speed-up from speculative decoding with a 3-token draft at 55% acceptance",
     ["Method: single-stream decode, 4-bit weights with group size 64, context 512, 3 warm-up runs and 10 measured runs per configuration. Power measured with powermetrics at 1 Hz.",
      "Observation: tokens per second tracks memory bandwidth almost linearly until the router and sampler become visible. The M3 Pro shows the lowest efficiency because of its narrower memory fabric under concurrent GPU and CPU traffic."],
     ["model", "chip", "tok/s", "GB/s eff", "% of peak", "W"], ["7B-q4", "14B-q4", "30B-A3B-q4", "35B-A3B-q4", "70B-q4", "8B-q8"], "bench"),
    ("Postmortem: 47-minute partial outage of the notifications platform", "the timeline and contributing factors", "an action-item table with owners, due dates and a measurable success criterion each",
     ["Summary: A config change reduced the Kafka consumer max.poll.interval.ms from 300000 to 30000 for the push-delivery workers. Slow downstream calls caused repeated consumer-group rebalances, and effective throughput collapsed to roughly 9% of normal.",
      "Detection: the delivery-lag alert fired after 11 minutes because it averaged over a 10 minute window. Customer reports reached support at minute 14.",
      "Mitigation: the change was reverted at minute 38, but lag drained only after the worker count was doubled at minute 47."],
     ["minute", "event", "lag (s)", "workers", "rebalances"], ["0", "6", "11", "14", "22", "31", "38", "47"], "pm"),
    ("Roofline analysis: fused RMSNorm + residual kernel", "the arithmetic intensity and the bound", "an estimate for the fused variant that also applies the router softmax",
     ["Kernel: y = (x + r) * rsqrt(mean((x + r)^2) + eps) * (1 + w). Hidden size 2048, fp16 activations, fp32 reduction. One threadgroup per row, 256 threads, simd_sum for the first stage.",
      "Peak figures used: 150 GB/s memory bandwidth and 4.6 TFLOP/s fp32 for the part under test. A kernel is memory-bound when its arithmetic intensity is below peak_flops / peak_bw, about 31 FLOP/byte here."],
     ["rows", "bytes moved", "FLOPs", "AI (F/B)", "t_mem us", "measured us"], ["1", "8", "64", "512", "2048", "8192"], "roof"),
    ("Problem set: probability and algorithms (with answer key)", "the hardest problem and its pitfalls", "three additional problems of increasing difficulty with full solutions",
     ["P1. A hash table with 2^16 buckets receives 50,000 uniformly random keys. What is the expected number of empty buckets? Answer: 2^16 * (1 - 2^-16)^50000 which is about 30,500.",
      "P2. Give an O(n log n) algorithm for the longest increasing subsequence and state why patience sorting's tails array stays sorted. P3. A fair die is rolled until the sum exceeds 100; estimate the expected number of rolls.",
      "P4. Prove that a binary heap built bottom-up takes O(n) comparisons. P5. Find the number of spanning trees of K_6 and verify it with Cayley's formula."],
     ["problem", "difficulty", "est. minutes", "topic", "needs code"], ["P1", "P2", "P3", "P4", "P5", "P6"], "prob"),
    ("Contract review: data-processing addendum, version diff", "the clauses that changed liability or sub-processor rules", "a negotiation brief proposing counter-language for the three riskiest changes",
     ["Section 4.2 (old): Processor shall notify Controller of a personal-data breach without undue delay and in any event within 72 hours. Section 4.2 (new): within 5 business days after Processor's confirmation of the breach.",
      "Section 7.1 (old): Liability is capped at twelve months of fees. Section 7.1 (new): capped at three months of fees, excluding breaches of Section 4, which are uncapped but limited to direct damages.",
      "Section 9.3 (new): Processor may engage sub-processors listed on its website, with notice published 10 days in advance; Controller's only remedy is termination of the affected service."],
     ["clause", "old", "new", "risk", "owner"], ["4.2", "5.1", "7.1", "8.4", "9.3", "11.2"], "contract"),
    ("API change review: v2 to v3 of the payments REST API", "the breaking changes in request and error semantics", "a migration guide with before/after request examples for the three most disruptive changes",
     ["POST /v3/charges now requires an Idempotency-Key header and rejects duplicates with 409 instead of silently creating a second charge. The amount field changes from a decimal string to an integer in minor units.",
      "GET /v3/charges is paginated with an opaque cursor and no longer supports offset. Webhook payloads gain an api_version field and the signature header changes from X-Sig to Webhook-Signature with a timestamped scheme."],
     ["endpoint", "change", "breaking", "client impact", "deprecation date"], ["POST /charges", "GET /charges", "POST /refunds", "GET /customers", "DELETE /cards/{id}", "webhooks"], "api"),
    ("Architecture note: speculative decoding with a multi-token-prediction head", "the acceptance-rate math and the verify cost", "a section on how top-k/top-p sampling changes the expected accepted length",
     ["Setup: a draft head proposes k tokens; the target model verifies them in a single batched forward pass. With per-position acceptance probabilities a1..ak, the expected tokens per verify step is 1 + a1 + a1a2 + ... + a1...ak.",
      "Cost model: a verify pass over k+1 positions costs roughly (1 + 0.15k) times a single decode step on a bandwidth-bound device because weights are read once; the draft head adds about 6% of a decode step."],
     ["k", "a1", "a2", "a3", "E[tokens]", "speedup"], ["1", "2", "3", "4"], "spec"),
    ("Capacity plan: streaming ingestion cluster, next two quarters", "the headroom assumptions", "a risk register with triggers for adding brokers and the cost impact",
     ["Current state: 18 brokers, 6 TB local NVMe each, replication factor 3, 92 MB/s average write per broker with a 3.1x daily peak. Consumer lag SLO is 30 s at p99.",
      "Growth assumptions: ingest volume +9% month over month driven by two new customers in Q1; retention extended from 3 to 7 days for the audit stream starting in February."],
     ["month", "ingest MB/s", "brokers needed", "disk used %", "net util %"], ["Dec", "Jan", "Feb", "Mar", "Apr", "May"], "cap"),
    ("Security review: token service threat model", "the replay and key-rotation risks", "a mitigation plan ranked by risk reduction per engineering week",
     ["Assets: signing keys (HSM-backed), refresh-token store, introspection endpoint. Trust boundaries: public edge, mesh, HSM network. Tokens are JWTs signed with ES256 and live 10 minutes; refresh tokens live 30 days and rotate on use.",
      "Findings so far: (a) the introspection endpoint accepts tokens signed by retired keys for up to 24 h after rotation (b) refresh reuse detection is per-node, so replay across nodes within the replication delay succeeds (c) kid is used for lookup before signature validation."],
     ["threat", "likelihood", "impact", "existing control", "residual"], ["replay", "key leak", "alg confusion", "kid injection", "stolen refresh", "clock skew"], "sec"),
    ("Migration plan: monolith billing module to a service", "the data ownership and cut-over sequence", "a rollback procedure for each phase with its data-consistency check",
     ["Phase 0 adds an anti-corruption layer around the billing tables. Phase 1 dual-writes invoices to the new service while reads stay on the monolith. Phase 2 moves reads behind a flag per tenant. Phase 3 stops the monolith writes and freezes the old tables.",
      "Risk: invoice numbering is a database sequence shared with the tax-reporting job. Dual writes must reserve numbers from one authority, and the nightly reconciliation must compare totals per tenant and per day."],
     ["phase", "duration (wk)", "tenants", "dual-write lag s", "mismatch %"], ["0", "1", "2", "3", "4"], "mig"),
    ("Lab notebook: quantization error versus group size", "the observed error trend and its explanation", "an experiment design to separate weight-rounding error from activation outlier error",
     ["Setup: a 2048x2048 projection with weights drawn from a Student-t (df=5) to mimic outliers, quantized with min-max affine codes at 3, 4, 5 and 8 bits. Metric is the relative Frobenius error of the matrix and the cosine of the output on 256 random activations.",
      "Hypothesis: error scales with the group range, so smaller groups help but increase scale/bias overhead. At 4 bits and group size 64 the overhead is 0.5 bit per weight with bf16 scale and bias."],
     ["bits", "group", "rel err", "cos", "bits/weight"], ["3", "4", "5", "6", "8"], "quant"),
    ("Compliance memo: data retention schedule for support transcripts", "the retention periods and deletion triggers", "a deletion-request runbook covering backups and analytics copies",
     ["Scope: chat and email transcripts, call recordings and attachments stored in the support platform and mirrored nightly into the analytics warehouse. Default retention is 24 months from ticket close, reduced to 90 days for transcripts flagged as containing payment-card digits.",
      "Gap analysis: the warehouse mirror is never purged, backups are kept 35 days, and the legal-hold flag is stored only in the ticketing system so it does not propagate to copies."],
     ["data class", "primary store", "retention (d)", "copies", "legal hold propagates"], ["chat", "email", "voice", "attachments", "payment-flagged", "analytics mirror"], "reg"),
]


def _gen_rows(kind: str, rng: random.Random, name: str):
    if kind == "wal":
        s = int(name)
        return [round(1.2 + rng.random() * 3 / s ** 0.3, 2), round(4 + rng.random() * 40 / s ** 0.2, 1), int(38000 * s ** 0.82 * (0.9 + rng.random() * 0.2)), int(900 * s ** 0.7)]
    if kind == "bench":
        return [rng.choice(["M3 Pro", "M3 Max", "M4 Max"]), round(rng.uniform(8, 95), 1), round(rng.uniform(60, 390), 0), f"{rng.randint(41, 88)}%", rng.randint(14, 62)]
    if kind == "pm":
        m = int(name)
        ev = {0: "config rolled out", 6: "first rebalance storm", 11: "lag alert fires", 14: "support escalation", 22: "workers scaled 12->24 (no effect)", 31: "root cause suspected", 38: "config reverted", 47: "lag drained"}[m]
        return [ev, m * 37 + rng.randint(0, 30), 12 if m < 22 else 24, rng.randint(2, 60)]
    if kind == "roof":
        r = int(name)
        b = r * 2048 * 2 * 3
        f = r * 2048 * 6
        return [b, f, round(f / b, 3), round(b / 150e9 * 1e6, 3), round(b / 150e9 * 1e6 * rng.uniform(1.05, 1.9) + 3.2, 3)]
    if kind == "prob":
        return [rng.choice(["easy", "medium", "hard"]), rng.randint(5, 40), rng.choice(["hashing", "DP", "probability", "heaps", "graphs", "counting"]), rng.choice(["yes", "no"])]
    if kind == "contract":
        return [rng.choice(["72h", "12 months fees", "30 days", "named list", "EU only"]), rng.choice(["5 business days", "3 months fees", "10 days", "website list", "global"]), rng.choice(["high", "medium", "low"]), rng.choice(["legal", "security", "procurement"])]
    if kind == "api":
        return [rng.choice(["required header", "integer minor units", "cursor pagination", "new error shape", "signature scheme"]), rng.choice(["yes", "yes", "no"]), rng.choice(["all clients", "mobile SDK", "server SDKs"]), f"2025-0{rng.randint(1, 9)}-{rng.randint(10, 28)}"]
    if kind == "spec":
        k = int(name)
        a1, a2, a3 = rng.uniform(0.7, 0.85), rng.uniform(0.5, 0.7), rng.uniform(0.35, 0.55)
        e = 1 + sum([a1, a1 * a2, a1 * a2 * a3][:k])
        return [round(a1, 3), round(a2, 3), round(a3, 3), round(e, 3), round(e / (1 + 0.15 * k + 0.06), 3)]
    if kind == "cap":
        i = ["Dec", "Jan", "Feb", "Mar", "Apr", "May"].index(name)
        v = 1656 * 1.09 ** i
        return [round(v), int(v / 92 * 1.0) + 1, round(38 + 6.5 * i + rng.random() * 3, 1), round(41 + 4 * i, 1)]
    if kind == "sec":
        return [rng.choice(["medium", "high", "low"]), rng.choice(["critical", "high", "medium"]), rng.choice(["rate limit", "HSM", "none", "short TTL"]), rng.choice(["medium", "low"])]
    if kind == "mig":
        return [rng.randint(1, 5), rng.randint(0, 40) * int(name), round(rng.uniform(0.1, 8.0), 1), round(rng.uniform(0.0, 0.9), 2)]
    if kind == "quant":
        b = int(name)
        g = rng.choice([32, 64, 128])
        return [g, round(0.55 / (2 ** (b - 3)) + rng.random() * 0.01, 4), round(1 - 0.02 / (2 ** (2 * (b - 3))), 5), round(b + 32 / g, 3)]
    if kind == "reg":
        return [rng.choice(["Zendesk", "S3", "warehouse", "tape"]), rng.choice([90, 365, 730, 1095, 2555]), rng.randint(1, 4), rng.choice(["yes", "no", "partial"])]
    return []


def dossier_groups() -> list[dict]:
    out = []
    for di, (title, focus, feat, intro, header, names, kind) in enumerate(DOSSIERS):
        rng = random.Random(f"ds{di}")
        rows = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
        for n in names:
            rows.append("| " + " | ".join([n] + [str(x) for x in _gen_rows(kind, rng, n)]) + " |")
        table = "\n".join(rows)
        app = []
        for n in range(26):
            app.append(f"run {n:02d}: {rng.choice(['latency', 'throughput', 'error_rate', 'queue_depth', 'cpu', 'residual'])}={rng.uniform(0.1, 999):.3f} (+/- {rng.uniform(0.01, 5):.2f}) host=node-{rng.randint(1, 48):02d} seed={rng.randint(1000, 9999)}")
        notes = f"Reviewer notes: numbers in the table were copied by hand from {rng.choice(['a spreadsheet export', 'the Grafana panel', 'the CI artifact', 'last quarter report'])} and have not been re-verified; units are as stated in the header."
        ctx = f"# {title}\n\n" + "\n\n".join(intro) + f"\n\n## Data\n\n{table}\n\n{notes}\n\n## Appendix: raw measurement log\n\n" + "\n".join(app)
        out.append({"kind": "dossier", "category": "long_dossier", "context": ctx, "tools": None, "tasks": _tasks("dossier", focus, feat)})
    return out


# --------------------------------------------------------------------------------------------------------------
# 5) group assembly + standalone prompts
# --------------------------------------------------------------------------------------------------------------
def build_r3_groups() -> list[dict]:
    """60 long-context groups: 20 real + 15 synthetic + 12 agentic + 13 dossier; each has a context, tools and 5 tasks."""
    groups = real_groups() + synthetic_groups() + agentic_groups() + dossier_groups()
    for i, g in enumerate(groups):
        g["prefix_id"] = f"ctx_{i:02d}"
    return groups


def group_prompts(groups: list[dict]) -> list[dict]:
    out = []
    for g in groups:
        for j, task in enumerate(g["tasks"]):
            out.append({
                "id": f"{g['prefix_id']}_t{j}",
                "category": g["category"],
                "messages": [{"role": "user", "content": f"{g['context']}\n\n---\nTask:\n{task}"}],
                "tools": g["tools"],
                "max_new": 200,
                "prefix_id": g["prefix_id"],
            })
    return out


FRESH = [
    "Write a C++20 coroutine-based generator type with a promise_type, explain the lifetime of the coroutine frame, and show a range-for usage that yields the first 10 primes.",
    "Explain how to implement a Metal compute kernel for a tiled 4-bit dequantize-matvec with simdgroup reductions. Describe the threadgroup size, the memory access pattern for scales, and how you avoid bank conflicts.",
    "In Rust, implement a bounded work-stealing deque for a thread pool using crossbeam-style epochs conceptually. Explain why steal operations need a SeqCst fence on one side.",
    "Write a Go program that fans out 1,000 HTTP health checks with a worker pool of 32, per-request timeouts, and a context that cancels the whole run on SIGINT. Show how results are aggregated without a data race.",
    "Write a Python asyncio task group helper that runs coroutines with a concurrency limit, collects exceptions without cancelling siblings, and returns results in input order.",
    "A fair coin is flipped until the pattern HTH appears. Compute the expected number of flips with a Markov chain, show the linear system, and give the final number.",
    "Prove that Dijkstra's algorithm fails with negative edge weights using a three-node counterexample, then explain how Johnson's algorithm reweights edges to fix it.",
    "Given a graph with n nodes and m edges, describe Tarjan's algorithm for finding bridges, state its complexity, and walk through it on a 6-node example you invent.",
    "Compute the probability that two random integers in [1, N] are coprime as N grows, derive the limit 6/pi^2 at a physicist's level of rigor, and mention one application in hashing.",
    "You roll three fair six-sided dice. What is the probability that the product is divisible by 12? Enumerate the cases systematically and give the exact fraction.",
    "A table events(user_id, ts, kind) has 800M rows. Write a SQL query for the 7-day rolling count of distinct users per day in PostgreSQL, explain why it is slow, and propose a pre-aggregation that makes it fast.",
    "Explain what a covering index is, show how an INCLUDE column changes an index-only scan in PostgreSQL, and give a case where adding the index makes writes noticeably slower.",
    "Describe how a window function with ROWS BETWEEN 6 PRECEDING AND CURRENT ROW differs from RANGE BETWEEN INTERVAL '6 days' PRECEDING AND CURRENT ROW, with a tiny dataset where the results differ.",
    "Explain how AES-GCM nonce reuse breaks confidentiality and authenticity. Show algebraically what an attacker learns from two ciphertexts under the same nonce and key.",
    "Design a password storage scheme using argon2id: choose parameters for a login server handling 200 logins/s on 16 cores, and justify memory, iterations and parallelism.",
    "Explain the difference between HMAC-based and signature-based webhook authentication, including replay protection with timestamps, and write verification pseudocode.",
    "Extract the following into JSON with keys vendor, invoice_no, date, lines (description, qty, unit_price) and total: 'Invoice 2024-0381 from Nordic Parts AB dated 3 March 2024: 12 x hydraulic fittings at 14.50 EUR, 4 x pressure gauges at 89 EUR, shipping 25 EUR.'",
    "Convert this free-text log into a JSON array of events with timestamp, severity and component: '09:14:02 WARN cache evicting 3.1GB; 09:14:05 ERROR db connection reset by peer; 09:14:06 INFO retry 1 of 3 succeeded'.",
    "Given the schema users(id, email, created_at) and orders(id, user_id, total, created_at), produce a JSON description of three useful indexes with the exact queries each one serves.",
    "Skriv en teknisk förklaring på svenska om hur en B-trädsindex fungerar, inklusive nodsplittring och varför höjden förblir låg även för miljarder rader.",
    "Förklara på svenska skillnaden mellan processer och trådar, och ge ett exempel där trådar ger sämre prestanda än processer i Python.",
    "Write an English technical summary (about 200 words) of how a copy-on-write filesystem takes snapshots, suitable for a runbook, and list two operational pitfalls.",
    "Skriv en kort incidentrapport på svenska för ett avbrott på 20 minuter orsakat av ett utgånget TLS-certifikat, med tidslinje, orsak och tre åtgärder.",
    "Compare B-tree, LSM-tree and hash-index storage engines on write amplification, read amplification and space amplification, with a small numeric example for each.",
    "Implement an LRU cache with O(1) get and put in Python without using OrderedDict, then explain how you would make it thread-safe with minimal contention.",
    "Write a C function that parses an IPv4 address string without using sscanf, rejecting leading zeros and values over 255, and write five test inputs including malformed ones.",
    "Explain false sharing with a concrete C++ example of two counters in one cache line, how to measure it with perf, and how alignas(64) fixes it.",
    "Describe how memory-mapped files interact with the page cache on macOS, what happens on a page fault for a file region, and when mmap is slower than read().",
    "Explain how a Bloom filter's false-positive rate depends on bits per element and the number of hash functions, derive the optimal k, and size a filter for 10 million keys at 1% error.",
    "Derive the expected number of comparisons in randomized quicksort as 2(n+1)H_n - 4n and explain the indicator-variable argument in plain language.",
    "Write a TypeScript function that deep-compares two JSON values with a cycle guard, returns a list of JSON-pointer paths that differ, and handle arrays as ordered sequences.",
    "Show how to implement rate limiting with a token bucket in Redis using a Lua script, including the atomicity argument and how to handle clock differences between app servers.",
    "A service has p50 20ms and p99 800ms. Explain how hedged requests at the p95 mark change the tail, give the cost in extra load, and the condition under which hedging hurts.",
    "Explain the CAP theorem's practical meaning for a leader-based replicated key-value store during a partition, and describe what a client sees under each choice.",
    "Explain the difference between optimistic and pessimistic locking, show an optimistic update in SQL with a version column, and discuss starvation under high contention.",
    "Write a bash one-liner pipeline that finds the 10 largest files under a directory modified in the last 7 days, handles spaces in names, and explain each stage.",
    "Describe how Kubernetes decides to evict a pod under memory pressure, including QoS classes and oom_score_adj, and what you would set for a latency-critical sidecar.",
    "Implement binary search for the first element greater than or equal to a target in Python, explain the loop invariant, and give three off-by-one traps.",
    "Explain the roofline model, how to place a matrix-vector product on it for a 2048x2048 fp16 matrix, and why batching changes the bound.",
    "Explain what NaN-boxing is, how a JavaScript engine can use it to store pointers and doubles in 64 bits, and a hazard when a platform uses 48-bit pointers with tag bits.",
    "A deployment pipeline needs blue/green with database migrations. Describe the expand/contract pattern step by step and give a safe sequence for renaming a column.",
    "Write a regular expression and a small parser to validate semantic version strings per semver 2.0, explain why a regex alone is insufficient for precedence comparison, and write the comparison.",
    "Estimate how much memory a 128k-token context KV cache needs for a model with 32 layers, 8 KV heads of dimension 128 in fp16, and explain two techniques that reduce it.",
    "Describe how a CRDT counter (PN-counter) merges concurrent increments and decrements across three replicas, with a worked example and the merge function in pseudocode.",
    "Explain why floating-point addition is not associative using a concrete example in float32, and how Kahan summation reduces the error. Give the error bound intuition.",
    "Describe a safe procedure for rotating a database password used by 40 microservices without downtime, including dual-credential windows and verification.",
    "Write a short postmortem template for a data-loss incident, with the five most important sections and what a good 'contributing factors' entry looks like versus a bad one.",
    "Show how to implement exponential backoff with full jitter, compare it to equal jitter and decorrelated jitter on retry storm behavior, and recommend one for a 5,000-client fleet.",
    "Explain how a ring buffer based logger can avoid allocations on the hot path in C++, including how it handles formatting and what happens when the buffer is full.",
    "Given a 3-layer neural network with ReLU, derive the gradient of the loss with respect to the first-layer weights using the chain rule, and explain where the dead-ReLU problem appears.",
    "Describe how to detect and handle clock drift in a distributed trace system when spans from different hosts appear to start before their parents.",
    "Write a precise definition of idempotency for an HTTP API, explain why PUT is idempotent but POST is not by default, and design an idempotency-key store with expiry.",
    "Explain how TCP congestion control (CUBIC vs BBR) responds to a 1% random loss link and why loss-based algorithms underperform there.",
]


def standalone_prompts() -> list[dict]:
    base = R2.build_r2_prompts()
    out = []
    for p in base:
        out.append({"id": f"s_{p['id']}", "category": p["category"], "messages": p["messages"], "tools": p.get("tools"), "max_new": 200, "prefix_id": ""})
    need = N_STANDALONE - len(out)
    for i, t in enumerate(FRESH[: max(0, need)]):
        out.append({"id": f"fresh_{i:02d}", "category": "fresh_standalone", "messages": [{"role": "user", "content": t}], "tools": None, "max_new": 200, "prefix_id": ""})
    return out[:N_STANDALONE]


def build_r3_prompts() -> list[dict]:
    """Untokenized prompts, shared-prefix groups contiguous first, standalone after."""
    return group_prompts(build_r3_groups()) + standalone_prompts()


# --------------------------------------------------------------------------------------------------------------
# tokenization + exact common-prefix computation
# --------------------------------------------------------------------------------------------------------------
def common_prefix_len(seqs: list[list[int]]) -> int:
    n = min(len(s) for s in seqs)
    for i in range(n):
        v = seqs[0][i]
        if any(s[i] != v for s in seqs[1:]):
            return i
    return n


class Encoder:
    def __init__(self, model_dir: Path, python: str):
        self.proc = subprocess.Popen([python, str(P.HELPER), "--model", str(model_dir)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        ready = json.loads(self.proc.stdout.readline())
        if not ready.get("ready"):
            raise SystemExit(f"tokenizer helper failed: {ready}")

    def encode(self, p: dict) -> tuple[list[int], bool]:
        req = {"op": "encode_chat", "messages": p["messages"], "reasoning_effort": "low"}
        if p["tools"]:
            req["tools"] = p["tools"]
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        resp = json.loads(self.proc.stdout.readline())
        if not resp.get("ok"):
            raise SystemExit(f"tokenize failed for {p['id']}: {resp.get('error')}")
        return resp["ids"], resp["starts_in_think"]

    def close(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=10)


def tokenize_groups(groups: list[dict], enc: Encoder) -> list[dict]:
    """Per group: encode all 5 prompts, shrink the context (tail lines) until every prompt fits <= MAX_PROMPT_TOK, then set
    prefix_ids/suffix_ids from the exact longest common token prefix and enforce the gates."""
    out = []
    for g in groups:
        for attempt in range(12):
            ps = group_prompts([g])
            enc_res = [enc.encode(p) for p in ps]
            if max(len(i) for i, _ in enc_res) <= MAX_PROMPT_TOK:
                break
            lines = g["context"].split("\n")
            keep = int(len(lines) * 0.92)
            g["context"] = "\n".join(lines[:keep])
            if g["kind"] in ("code", "dossier") and g["context"].count("```") % 2 == 1:
                g["context"] += "\n```"
        else:
            raise SystemExit(f"{g['prefix_id']}: could not fit <= {MAX_PROMPT_TOK} tokens")
        ids = [i for i, _ in enc_res]
        c = common_prefix_len(ids)
        for p, (i, think) in zip(ps, enc_res):
            p["prompt_ids"], p["starts_in_think"] = i, think
            p["prefix_ids"], p["suffix_ids"] = i[:c], i[c:]
            p["common_len"] = c
            if c < MIN_COMMON or len(p["suffix_ids"]) < MIN_SUFFIX or len(i) > MAX_PROMPT_TOK:
                raise SystemExit(f"{p['id']}: gate failed common={c} suffix={len(p['suffix_ids'])} total={len(i)}")
            out.append(p)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", type=Path, default=None)
    ap.add_argument("--model-dir", type=Path, default=P.DEFAULT_MODEL_DIR)
    ap.add_argument("--out", type=Path, default=Path("artifacts/prompts_mtp_train_r3.jsonl"))
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args()

    holdout = args.holdout or find_holdout()
    if holdout is None:
        raise SystemExit("frozen holdout json not found")
    groups = build_r3_groups()
    standalone = standalone_prompts()
    hold = P.collect_strings(json.loads(holdout.read_text()), [])
    bad = P.check_no_overlap(group_prompts(groups) + standalone, hold)
    if bad:
        raise SystemExit(f"OVERLAP with holdout (refusing to write): {bad}")
    print(f"[prompts_r3] {len(groups)} groups, {len(standalone)} standalone, 0 overlap vs {len(hold)} holdout strings ({holdout})")
    enc = Encoder(args.model_dir, args.python)
    try:
        long_ps = tokenize_groups(groups, enc)
        for p in standalone:
            ids, think = enc.encode(p)
            if len(ids) > MAX_PROMPT_TOK:
                raise SystemExit(f"{p['id']} too long ({len(ids)} tok)")
            p["prompt_ids"], p["starts_in_think"] = ids, think
    finally:
        enc.close()
    # re-check overlap after any context trimming (trimming only removes text, but be strict)
    bad = P.check_no_overlap(long_ps + standalone, hold)
    if bad:
        raise SystemExit(f"OVERLAP after trim: {bad}")
    allp = long_ps + standalone
    L = sorted(len(p["prompt_ids"]) for p in allp)
    print(f"[prompts_r3] {len(allp)} prompts; prompt_len min={L[0]} median={L[len(L) // 2]} max={L[-1]}; common_len min={min(p['common_len'] for p in long_ps)}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for p in allp:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"[prompts_r3] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
