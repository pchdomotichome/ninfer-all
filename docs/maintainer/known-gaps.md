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
