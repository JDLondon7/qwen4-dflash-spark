# Qwen4-35B-A3B NVFP4 + DFlash2 on one DGX Spark

**A serving recipe for [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) with its [DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) on vLLM, on a single DGX Spark (GB10).**
Stock vLLM can't use the DFlash2 drafter with Qwen4: it refuses the method, and the model doesn't expose the hidden states the drafter reads. This repo ships a two-file patch that fixes both, a Dockerfile that applies it to a pinned vLLM nightly, and the launcher and benchmarks behind the numbers below.

<sub>by <a href="https://github.com/JDLondon7">JDLondon7</a> · measured 5 December 2026</sub>

|  | No speculation | **This recipe (DFlash2, K=3)** |
|---|---:|---:|
| Greedy decode, code | 39.1 tok/s | **87.0 tok/s** (2.2×) |
| Greedy decode, math | 39.1 tok/s | **92.1 tok/s** (2.4×) |
| Greedy decode, JSON | 39.0 tok/s | **81.2 tok/s** (2.1×) |
| Greedy decode, prose | 38.6 tok/s | **48.0 tok/s** (1.2×) |
| Bench4, 500 tokens (sampled) | 38.8 / 38.9 tok/s | **52.1 / 55.5 tok/s** |
| Bench4, 3 parallel requests | 89.8 tok/s | **144.8 tok/s** |
| Mean acceptance length | – | 3.06 greedy, 2.13 sampled |
| Context | 262,144 | 262,144 |

*Same image, same machine, same benchmarks: [`results/run01`](results/run01_nospec.txt) vs [`results/run02`](results/run02_dflash_k3.txt). Greedy figures are 400-token completions with thinking off ([`bench/greedy_probe.py`](bench/greedy_probe.py)).*

The drafter helps most where text is predictable: code, math and structured output. Free prose gains least.

---

## Quick start

```bash
git clone https://github.com/JDLondon7/qwen4-dflash-spark && cd qwen4-dflash-spark
./download.sh        # ~47 GB target + 0.8 GB drafter into ~/models (resumable, pinned revisions)
./serve.sh           # first run builds the patched image (~2 min plus the base pull), then boots in ~2 min
curl -s localhost:8000/v1/models
./stop.sh
```

The server speaks the OpenAI API on `127.0.0.1:8000`, with reasoning and tool calling on (`qwen4` parsers). To reach it from another machine, set `HOST=0.0.0.0 API_KEY=...`, or use an SSH tunnel.

Thinking is on by default. Turn it off per request with `"chat_template_kwargs": {"enable_thinking": false}`, or set its depth with `"reasoning_effort"`: `low`, `high` or `xhigh`.

You need Docker with the NVIDIA runtime and about 80 GB of free disk: 47 GB for the model and about 28 GB for the vLLM base image.

## The patch

[`patches/0001-qwen4exp-dflash-block-input.patch`](patches/0001-qwen4exp-dflash-block-input.patch) changes two files in vLLM nightly `f8d35134`:

1. **`models/qwen4_exp/nvidia/model.py`.** `Qwen4ExpModel` becomes an `EagleModelMixin`, so it can hand auxiliary hidden states to a drafter. The important choice is *which* state. Qwen4 keeps several hyper-connection (HC) streams per token, and the drafter wants one vector per tapped layer. The patch taps the **HC-mixed block input**: the `block_input` that `attn_hc.mix(...)` / `combine_and_mix(...)` return at the start of decoder layer *L*. That is the output of layer *L−1*, which is what the drafter's `target_layer_ids` `[19, 23, 27, 31, 35]` mean, and the same point SGLang's DFlash path reads. Others measured acceptance falling from about 4.7 to 2.9 on code when you average the streams instead (see Upstream).
2. **`model_executor/models/config.py`.** Qwen4Exp's speculative-method allowlist admits `dflash`. Before, it allowed only the native MTP head and n-gram.

The [`Dockerfile`](Dockerfile) applies it to `vllm/vllm-openai@sha256:962500db…` and fails the build if the patch doesn't land. To use it on another build: `patch -d $(python3 -c "import os,vllm;print(os.path.dirname(vllm.__file__))") -p1 < patches/0001-*.patch`. It is tested only at PP=1 without HC sequence parallelism.

### Upstream

This is a stopgap until vLLM merges it. The work is in [vllm#66787](https://github.com/vllm-project/vllm/pull/66787) (issue [#56088](https://github.com/vllm-project/vllm/issues/56088)). Recent commits there make the capture selectable per drafter, with `block_input` for this one. Once that lands, use stock vLLM and drop the patch.

## The recipe

All defaults in `serve.sh`:

| Setting | Value | Why |
|---|---|---|
| Speculation | DFlash2, `num_speculative_tokens: 3`, `rejection_sample_method: block` | K=3 was the best balance in tuning; K=7 drafts more but the Spark pays for it on every step |
| KV cache | `fp8` | half the KV memory of BF16 |
| Engram (n-gram) table | `{"disk_offload": true}` | the model's 19 GiB n-gram table is read through the page cache instead of pinned in RAM, leaving that memory free |
| `--gpu-memory-utilization` | `0.62` | leaves 19–25 GiB of the Spark's 121 GiB free at steady state, enough for a desktop or a small co-tenant |
| Context / sequences | 262,144 / 8 | |
| Prefix caching, chunked prefill | on | |

### How we got there

Tuning ran this morning on the same vLLM image, the same drafter file and a fine-tuned derivative of the same base model. The two runs in `results/` then confirmed the winner on the RadixArk checkpoint. Bench4 figures are tok/s (100-token single / 3 parallel / 500-token single):

| Change | Bench4 | Acceptance | Verdict |
|---|---|---|---|
| No speculation | 39 / 93 / 34–40 | – | baseline |
| Native MTP, K=3 | 46–50 / 103 / 44 | 2.0 | slower than K=1 |
| Native MTP, K=2 | 45–52 / 106 / 54–55 | 2.1 | |
| Native MTP, K=1 | 48–55 / 121 / 53–57 | 1.8 | best MTP |
| Engram table on GPU (MTP K=1) | 52–55 / 116 / 54–55 | 1.8 | no gain, costs 19 GiB: rejected |
| b12x MoE backend (no spec) | 40 / 90 / 41 | – | +2%, and won't load with the BF16 MTP head: rejected |
| DFlash2 K=7, block | 59–65 / 125 / 52–57 | 3.2 / 2.4 | |
| DFlash2 K=4, block | 53–63 / 144 / 54–56 | 2.6 / 2.1 | |
| DFlash2 K=2, block | 54–61 / 128 / 53–55 | 2.1 / 2.0 | |
| DFlash2 K=3, standard rejection | 56–67 / 136 / 55–64 | 2.6 / 2.4 | within noise of block |
| **DFlash2 K=3, block** | 62–65 / 125 / 58–59 | 2.7 / 2.2 | **kept**: best on the code/math/JSON probe |

The DFlash2 rows sit within a few tok/s of each other on Bench4, which is prose and single-run. The greedy probe across prompt types decided it. Pick K for your workload with `SPEC_K=` if you care about the last few percent.

## Memory on the GB10

The Spark's CPU and GPU share 121 GiB, and the OOM killer can take your desktop instead of vLLM. With the defaults, about **19–25 GiB stays free** at steady state. That leaves a KV pool of 2.2M tokens with DFlash, 8.5 full-length requests.

`serve.sh` also starts [`scripts/memguard.sh`](scripts/memguard.sh), which stops the model container if `MemAvailable` drops below `GUARD_GIB` (4 by default). That way the model is what goes, not your desktop. Set `GUARD_GIB=0` to turn it off.

## Configuration

Every knob is an environment variable for `serve.sh`. `DRY_RUN=1 ./serve.sh` prints the full docker command and starts nothing.

| Variable | Default | Notes |
|---|---|---|
| `MODEL_DIR` / `DRAFT_DIR` | `~/models/Qwen4-35B-A3B-NVFP4` / `~/models/Qwen4-35B-A3B-Dflash2` | where `download.sh` puts them |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | `0.0.0.0` exposes the API; set `API_KEY` with it |
| `SPEC` | `dflash` | `mtp` uses the model's own MTP head; `off` disables speculation |
| `SPEC_K` | `3` | draft tokens per step (use `1` with `SPEC=mtp`) |
| `VERIFY` | `block` | DFlash rejection sampler: `block` or `standard` |
| `ENGRAM` | `disk` | `cpu` (vLLM default, pinned RAM) or `gpu` |
| `GPU_UTIL` | `0.62` | |
| `MAX_LEN` / `MAX_SEQS` | `262144` / `8` | |
| `KV_DTYPE` | `fp8` | |
| `GUARD_GIB` | `4` | memory-guard floor; `0` = off |
| `IMAGE` | `qwen4-dflash-spark:vllm-f8d35134` | built from `./Dockerfile` if missing |
| `EXTRA_ARGS` / `EXTRA_DOCKER_ARGS` | empty | appended to `vllm serve` and `docker run` |

## Reproduce a run

```bash
SPEC_K=4 bench/ab.sh k4    # boots the variant, measures it, writes results/run03_k4.{txt,serve.sh,greedy.json}
```

[`bench/ab.sh`](bench/ab.sh) runs [Bench4](bench/bench4.sh), the spec-decode acceptance counters and the greedy probe (two passes; the second is reported).

## Test bench and honest gaps

- **Hardware and software:** one DGX Spark (GB10), driver 580.95.05, kernel 6.14.0-1013-nvidia. vLLM `0.35.0rc1.dev290+gf8d351340` (nightly image `sha256:962500db…`), PyTorch 2.14.0+cu130, FlashInfer 0.7.6.post1. Model revision `7d83fac3`, drafter revision `cb9d9b21`.
- **Scope of the evidence.** One machine, short prompts, few repeats. Good for ranking configurations, not a spec for your box. Prefill and long-context speed were not benchmarked here.
- **Output is not byte-identical to no-speculation**, even greedy. NVFP4 kernels give slightly different results at different batch shapes, and speculation changes the batch shape. We checked answers instead: the math answer (14:22) and the JSON are correct with and without the drafter (`results/*.greedy.json`). No benchmark-grade quality evaluation was run.
- **Not tested:** pipeline parallel, HC sequence parallel, multi-node, prefix-cache interaction with very long multi-turn chats.
- **If you want more speed:** [tonyd2wild's repo](https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark) runs the same checkpoint and drafter on the TensorFold engine and reports higher single-stream numbers. This repo is for people who want to stay on vLLM.

## Credits

- **RadixArk** for the [NVFP4 checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) and the [DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).
- The **vLLM#56088 / #66787** contributors: seanphan for the issue, Lucky-Lodhi2004 (#56295) for the method allowlist, mercant1982 and Harry-2546 for the aux-state capture, tomasruizt for review and H200 validation, and TensorRaya for the selectable capture.
- **MKRWW** ([dflash2-qwen4-vllm](https://github.com/MKRWW/dflash2-qwen4-vllm)) for the layer-and-stream tap sweep that shows why `block_input` is the right tap.
- **tonyd2wild** ([Qwen4-35B-A3B-DGX-Spark](https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark)) and **drowzeys/keys** for the Spark DFlash2 work on TensorFold.
- **SGLang**, whose DFlash path defines the capture point; **vLLM** and **Qwen** for the engine and the model.

## License

The scripts, patch and write-up in this repository are MIT ([`LICENSE`](LICENSE)). The patch modifies vLLM, which is Apache-2.0. The model and drafter are not covered: see their model cards (the checkpoint is Apache-2.0).
