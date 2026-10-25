# Known gaps

Defects and shortfalls found in this fork that are not yet fixed. Each entry says what it is, how
it was found, how to see it, and what the fix would touch, so it can be picked up without
rediscovering it.

Fixed items do not stay here; the commit that fixes one removes its entry.

## Router: preset options that the `HttpServer` never receives

**Status:** open. Worked around in our deployment, not fixed in the code.

**What.** In router mode an option written only in the `[*]` section of `--models-preset` is ignored
if the single `HttpServer` is what consumes it. `--request-log-jsonl` is the one we hit: the request
log stops being written entirely, with no error.

**Cause.** There is one `HttpServer` and it is built from the process options:

- `apps/serve/main.cpp:248` — `options = parse_serve_options(argc, argv)`, the command line only
- `apps/serve/main.cpp:322` — `HttpServer server(options, ...)`
- `src/serve/http_server.cpp:304` — `request_jsonl_(options_.request_log_jsonl, ...)`

The preset does not feed that `options`. `src/serve/model_catalog.cpp` turns `[*]` into
`global_arguments`, and those are only prepended to each **model's** arguments (line 209), which
reach `parse_serve_options` → `GenerationService`. `GenerationService` never constructs an
`HttpServer`.

So every `[*]` option is correct for the Engine and invisible to the server that answers requests.

**How it misled us.** `GET /models` returns `status.args`, which is the model's argument vector, not
the server's effective options. The flag is plainly visible there and does nothing. Our own
`ExecStart` carried the matching wrong belief: "the request log is written by the router from the
preset's log".

**How to see it.**

```bash
# --request-log-jsonl in the preset's [*], absent from the command line.
curl -s -XPOST localhost:9081/v1/chat/completions \
  -d '{"model":"<one of the catalog>","messages":[{"role":"user","content":"hola"}],"max_tokens":16}'
stat -c%s <the jsonl path>                  # unchanged
ls -l /proc/<pid of ninfer-serve>/fd | grep jsonl   # nothing
```

**Workaround.** Give the flag on the command line; it is then a process option and works. This is
what our `ninfer-router.service` does.

**What a fix touches.** Before the `HttpServer` is constructed in `main.cpp`, parse the preset's
`global_arguments` and merge them into `options` with the precedence `model_catalog.cpp` already
documents (global section < model section < command line). That needs `build_catalog` to hand back
`global_arguments`. Two constraints: `host`, `port` and `api_key` are the router's own and are
assigned after parsing (`main.cpp:411-413`), so the merge must not overwrite them; and the merge
should cover only what the `HttpServer` consumes, since the Engine's options already arrive by their
own path. The alternative is to construct `JsonlRequestLog` from the Engine's options in router mode
rather than the process's.

**Not yet audited:** whether any other preset `[*]` option is consumed by the `HttpServer` and so
affected the same way.

## Dense attention: the BF16 cases and the packed-GQA prompt tier fail their oracles

**Status:** open, pre-existing on `master` since the 2026-10-19 upstream merge (`5600393d`). The
2026-10-21 upstream merge does not touch it: `git diff master..HEAD -- src/ops/softmax_attention
tests/ops/softmax_attention tests/ops/op_tester.h` is empty.

**What.** Four bundled tests are red on the RTX 3090 (GPU 1, free device, 24 GB):

```bash
CUDA_VISIBLE_DEVICES=1 ctest --test-dir build-sm86 -R "^ninfer_softmax_attention(_test|_dflash2_test|_pack_gqa_test|_wide_test)$"
```

- `ninfer_softmax_attention_test`, `..._dflash2_test` and `..._wide_test` report
  `reduction criterion failed at index ...` with deltas far past rounding (`actual=-11.1875
  reference=-0.00579883`), only in `bf16` cases, cached and plain, mapping `identity`, `offset` and
  `fragmented`.
- `ninfer_softmax_attention_pack_gqa_test` throws `cudaMalloc failed: cudaErrorMemoryAllocation:
  out of memory` on that same free device (a 20 GiB allocation succeeds there, so the request is
  larger than the card rather than the card being full).

The 2026-10-12 full run (`logs/ctest-merge.log`) passed all four, and the only dense-attention
change since is in `src/ops/softmax_attention/dense/causal_cache/small_t.cu` / `small_t.cuh`
(`242de2cf`, carried into `master` by `5600393d`): the BF16 tile-aligned split count
(`causal_small_t_split_count`), the extra peak window in `causal_small_t_launch_capacity`, and the
int8 geometry guard. Those paths are the prime suspect; the failing runs above are all BF16 or
packed-GQA, which is where that change acts.

**Why it matters to us.** Our served profiles use `--kv-dtype rk4v4` / `rk8v4`, which are not the
failing cases, but `--kv-dtype bf16` is the executable default, so a default launch reaches the red
path.

**What a fix touches.** Rerun with each failing case isolated (`--pack-gqa-only`, `--wide-only`,
`--quantized-depth-only`) and compare `causal_small_t_split_count` / `launch_capacity` against the
envelope the reducer allocates; the int8 route guard in the same commit is the other candidate.
Then either correct the partition/capacity or, if the change is only valid for the verify window,
gate it as its comment says it is.

## Flash-Next: the CPU share can wedge the engine against the device's `prepared` spin

**Status:** open. Worked around in our deployment with `NINFER_CUDA_SYNC=blocking`, not fixed in the
code.

**What.** A streaming request on `qwen38-flash-next-fast` (8,296-token prompt, two tools, about
10,000 output tokens) stopped producing tokens and never finished. The engine stayed at GPU 100%
and about 494% CPU, logging `throughput | 5.0s | running 1 (decode-ready 1)` with no token count,
for as long as it was left running (over 10 minutes). The request never returns and the only way
out is restarting the process; the HTTP client waits forever.

**Evidence.** `gdb -p <pid> -batch -ex "thread apply all bt"`, 43 threads, three groups:

- The miss-service thread is in `ExpertMisses::Impl::serve_request` (`expert_misses.cu:642`) →
  `compute_cpu` (`:496`) → the `issue` lambda → `cudaEventRecord` (`:693` / `:796`) →
  `cuEventRecord` → blocked on a `pthread_rwlock_rdlock` inside libcuda.
- The engine thread is inside `cudaStreamSynchronize`.
- Eight threads are inside `CpuSpinPool::work`, spinning.

**Mechanism.** The verify kernel's `wait_box` spins on `box->prepared` until it matches the request
sequence (`expert_misses.cu:151`, `__nanosleep(128)`). The host publishes it at the very end of
`serve_request` (`:847`), after the CPU share has recorded its events and issued its copies. The
engine reaches its stream synchronization while that kernel is still spinning; with
`cudaDeviceScheduleAuto` (what this host gets, logged at startup as `CUDA sync auto`) the
synchronization spins too and the miss thread's next CUDA call blocks on the driver's context
lock. Nobody reaches line 847, so the device waits forever, and the CPU pool spins because the work
it feeds never completes. The exact lock discipline is inside the driver; the stacks above are the
observable evidence for the circular wait.

**Trigger.** One decode round where the CPU share has work (`--expert-dma-share auto` is the
default) and the engine synchronizes its stream before the host has published. It is a race: the
same binary and profile did **not** hang on

- 18,000 tokens without tools (176 s, decode falls to ~41 t/s as the 32k context fills), and
- 15,000 tokens with a reused 8k prefix plus streaming (104 s, ~150 t/s).

Length, prefix reuse and streaming are not sufficient on their own; tool calls were present in the
request that hung and not in the two that did not, so they remain the one difference not exercised.

**How to see it.** The request log shows a `request_start` with no matching `request_done` and
`throughput` events with `running 1 (decode-ready 1)` and no token count. `nvidia-smi` shows the
engine's GPU pegged at 100% while the client receives nothing. Attach with the `gdb` command above
before restarting, or the evidence is lost.

**Not the same as the OOM burst.** Around the start of the affected request the journal repeats
`CUDA cleanup failed during cudaSetDevice: cudaErrorMemoryAllocation` (VRAM was at 23.6 GiB of 24
GiB). That comes from upstream's new threads restoring the previous device (0, which Lemonade
fills) instead of the engine's; our `c14f21dd` bound the miss service's own threads, but not every
new thread. It is harmless on its own, but it marks the memory pressure of that window.

**Workaround.** `Environment=NINFER_CUDA_SYNC=blocking` in `ninfer-router.service`, which selects
`cudaDeviceScheduleBlockingSync`: the synchronization releases the CPU instead of spinning, so the
miss thread's CUDA calls proceed and `prepared` is published. Measured on the 2k A/B with the draft
floor: 151.54 / 151.59 t/s against 150.3 with `auto`, i.e. no cost outside run-to-run noise.
`yield` is the untested alternative. `--expert-dma-share 1` also removes the risk by removing the
CPU share, at a measured 8.8% (135.6 vs 147.5 t/s).

**What a fix touches.** Host progress must not depend on a CUDA call that can serialize behind the
engine's stream synchronization. The narrowest fix is to publish a first-stage `prepared` before
any CUDA call and issue the copies against a second mailbox state the device only consumes after
it has the products (the box already carries a `requested`/`prepared` pair; it needs a stage
between them). The robust one is a bounded device wait that falls back to the GPU computing the
unpublished experts, which changes the split accounting. A third option is to make
`cudaDeviceScheduleBlockingSync` the default whenever host residency and a CPU share are both on;
that is a startup policy change in `src/core/device.cu:161`, not a fix of the ordering.

## Flash-Next 256k profile budgets 8x the host KV the reference engine needs

**Status:** open, pending measurement.

**What.** `[qwen38-flash-next-256k-hybrid]` sets `host-kv-mib = 24576`. Strata, running the same
IQ3_XXS quant at `--max-context 262144 --kv int8 --kv-resident 32768`, keeps the entire 262k KV in
**3.09 GiB** of pinned RAM (`KV streaming: 32768 of 262144 cells per QSA layer in VRAM, the K/V in
3.09 GiB of pinned RAM`). On a 77 GiB box that already pins ~40 GiB of experts, a 24 GiB KV budget
competes with the expert arena and buys nothing measured.

**How it showed up.** `[qwen38-flash-next-iq3xxs]` holds `kv-capacity = 262144` with `rk4v4`
entirely in VRAM and measured 80.4 t/s at 262k; the same quant at 32768 measures ~93 t/s
(`references/ab-iq3xxs-32k-tetris-2026-10-22.md`). The 262k path has never been measured with a
host-KV budget sized like the reference engine's, so the 80.4 number conflates capacity cost with
budget size.

**How to see it.** Run one request per budget at 262k and read `ctx.occupancy.host_kv_bytes` in
`/root/ninfer-lab/logs/server.requests.jsonl`; it reports what was actually allocated rather than
what the preset asked for.

**What a fix touches.** Nothing in the engine if the budget is simply wrong: lower `host-kv-mib`
in the 256k profiles to cover the real KV size with headroom, and confirm decode t/s at 262k
against the 32k baseline. Only if a small budget starves the pool does this become a sizing bug in
how the budget is split between pool and snapshots.

## Coding A/B: the reduced preset-parser test does not discriminate, and the 32k Flash profiles thrash

**Status:** open, evaluation/test gap. No engine code change.

**What.** On 2026-10-23 we ran the same reduced C++ preset-parser task through four models in real
OpenCode sessions with the same prompt, repo and tools. Three passed the visible and hidden tests:
35B Compact (`apex35b-mtp`) in 4:25 with 54 tool calls, 5 errors and +101/−40; 27B Q4 (`dirk-27b`)
in 3:19 with 15 tool calls, 0 errors and +49/−7; Flash-Next fast 32k
(`qwen38-flash-next-fast`) in 49:27 across two sessions with 144 tool calls, 8 errors and
+67/−43. IQ3XXS 32k did not finish: after 46:44 it still did not compile because it replaced the
public `Preset parse_preset(std::istream&)` API with `Presets parse_presets(const std::string&)`
and then tried to edit a non-existent `ini.cpp`.

**Why it matters.** Pass/fail on this task does not separate the models; process and edge-case
fidelity do. The 35B is the throughput/context choice (168 t/s, 262k), but its generated parser maps
`\n` and `\t` to newline/tab instead of the literal `n`/`t` the contract requires, treats a quote in
an unquoted value as opening a quoted region, and is lenient with trailing junk after a closing
quote or `]`. The 27B was the cleanest process and smallest diff, but also accepts trailing junk and
drops escaped edge whitespace. Flash-Next fast produced the strictest implementation, yet spent
3.1M input tokens re-reading the repo and never delivered the required report. At 32k it is not a
coding agent; at 256k it is still slow at long context (~28.7 t/s at 104k) and competes for host RAM.

**Coverage gap.** The hidden suite does not cover `\n`/`\t` as literal escapes, escaped leading or
trailing whitespace in unquoted values, trailing junk after a closing quote or `]`, or an
unterminated quote. The extra check we ran (`extra_check.cpp`, outside the repo) showed the 27B and
Flash solutions drop both leading and trailing escaped spaces, while the 35B preserves the leading
space but drops the trailing one; 35B additionally fails the `\n`/`\t` cases. Do not treat a
hidden-test pass as full contract coverage.

**How to see it.** `/root/ninfer-lab/references/ab-coding-preset-parser-2026-10-23.md` has the tables
and per-run detail; `/tmp/opencode/ab-test/` has the kit, `results.md`, `extra_check.cpp` and the
four run directories; the session records are in `~/.local/share/opencode/opencode.db`
(`session_v2`, `session_message`).

**What a fix touches.** Add those missing cases to the hidden suite, then run a second A/B on a real
ninfer bug or a code review with an injected bug. Use the same context window for every model, a hard
30-minute stop, a required four-part report, and record pass/fail, wall time, tool calls, errors and
input tokens. No engine change follows from this entry; the model-role decision is 35B daily with a
test gate, 27B bounded reviewer/worker, Flash-Next 256k only for genuine long-context escalation, and
IQ3XXS out.

