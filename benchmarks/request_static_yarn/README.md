# H200 qualification of request-static YaRN

This directory is an experimental qualification harness for upstream draft
[vLLM PR #53964](https://github.com/vllm-project/vllm/pull/53964),
not an independent implementation or a production release. The engine is
pinned to the contributor's commit `7ba5fd5e671e210b9e3d3f423ff2e1bf48314f45`.
Retain the original authorship and license. The draft currently has merge
conflicts with upstream main; do not use this branch as a substitute for a
maintained production release without a reviewed forward port and validation.

## Preconditions

Build the pinned engine in a separate development environment using its
upstream build instructions. Run a single, isolated test server on the H200.
Do not expose development endpoints or replace the production service. Pause
other GPU workloads for the initial qualification. Record the exact image
or build digest, source commit, HF model/tokenizer revision, NVIDIA driver,
CUDA version, and all engine options. Start with BF16 weights and KV cache,
FP32 recurrent state, prefix caching enabled, and no speculative decoding.
Check the startup log for the actual cache capacity and effective settings.

The draft documents this opt-in configuration:

```text
--request-static-yarn-factors 1 2 4
--max-model-len 1000000
--enable-prefix-caching
--enable-prompt-tokens-details
--generation-config vllm
```

Also supply the Qwen3.8-27B YaRN 4.0 HF overrides documented in
`docs/features/context_extension.md`. Do not silently cap the output budget;
the smoke test depends on exact admission boundaries. The API must expose
`/tokenize`, `/v1/completions`, and `/metrics`. Run with no other clients.

## Run

The harness uses only the Python standard library. Provide an API key via
`VLLM_API_KEY` if required. Supply the **actual** model and engine revisions
as audit metadata. The harness does not independently attest those values.

```bash
cd benchmarks/request_static_yarn
../../.venv/bin/python -m unittest -v test_qualify
../../.venv/bin/python qualify.py \
  --base-url http://127.0.0.1:8002 \
  --model qwen/qwen3.8-27b \
  --model-revision YOUR_PINNED_HF_COMMIT \
  --engine-revision YOUR_BUILD_COMMIT \
  --output smoke.json
```

The script uses a synthetic 8192-token prefix and identical cache salt across
profiles; output is forced to stop after one token. The six requests straddle
the 262144 and 524288 boundaries and reach a budget of 1000000 tokens.
Completed-request counter deltas must identify the correct factor, the first
request in each profile must miss the prefix cache, and the second must hit.
It fails closed if required usage fields or counters are unavailable. It
records partial results on failure and refuses to overwrite previous reports.
A separate `--full-context` run with a new output filename submits 999999 input
tokens plus one output token. This is expensive and may fail on available VRAM.
It is a capacity smoke test, not a quality benchmark. Do not run it on production.

## Required before promotion

| Gate | Evidence required |
| --- | --- |
| Reference equivalence | Paired native, static YaRN 2/4 and adaptive runs with matching effective profile, exact model revision, BF16 weights/KV and FP32 recurrent state; establish tolerances from repeated reference runs. |
| Admission and APC | Six-case smoke report; same-profile cache hits and zero cross-profile hits. |
| Hybrid state isolation | Upstream cache tests plus forced preemption, cancellation, eviction, slot reuse and mixed-profile requests on H200. |
| Actual long context | 350K, 500K, 750K and near-1M input/output tests; inspect measured cache capacity and OOM/preemption. |
| Quality | Paired coding, tool-call, retrieval, factuality and agent tasks; compare native/512K/1M static references and adaptive, with sufficient samples and confidence intervals. |
| Performance | Cold/warm TTFT, TPOT, aggregate goodput, peak VRAM and cache hit rates; concurrency 1/4/8/16 as capacity permits. Target <2% direct throughput regression in matched homogeneous tests and <5% mixed-profile overhead excluding cache misses; targets are not measured results. |
| Production conditions | Repeat with RAG services, intended scheduler settings, streaming, real OpenCode/Hermes workloads, and rollback. |
| Release | Human review, upstream compatibility/rebase, full lint/CI, CUDA Graphs/fused-kernel tests, and documented unsupported combinations. |

The smoke test alone cannot prove numerical equivalence, GDN checkpoint
isolation, actual same-batch execution, quality, generation speed, or exact
reproducibility. Those are separate gates. The original draft reports
768 MiB added table memory on Blackwell with FP8 KV; the actual memory cost
on H200 BF16 must be measured, particularly because this revision pads mRoPE
position tables by four. Resumable requests are rejected by the draft.

## Local validation at creation

- The five new standard-library tests passed locally (CPU-only).
- Seven existing tests in `tests/config/test_rope.py` passed in isolation
  against the exact `vllm/config/rope.py` and test blobs from the draft.
- No GPU, installed vLLM runtime, full repository checkout, or real inference
  server was available in the authoring environment. Neither full upstream CI
  nor the H200 API smoke test has been run here.

AI assistance was used for the qualification tooling and documentation.
