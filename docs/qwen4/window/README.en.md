# Experimental Research Preview 2 — Source Release

[中文](README.md) · [Build pins](../../../runtime/qwen4_window/README.md) · [First preview](../preview/RUN.md)

Source only, no new image. 80K+2048 is primary; 96K+512 is experimental and opt-in. One 310P3 chip on Atlas 300I DUO, TP1, Eco W4, FP16 KV, one slot, offline text, greedy K0, thinking off, no APC or MTP. Not HTTP, concurrency, chat continuation or MRv2. Input includes the rendered template. Over-limit requests are rejected, not truncated. Reducing the output budget does not increase the input limit.

[2026-12-29 independent replay](replay.md): two alternating short/full cycles per profile, separate W8 TP2 measurements, verification and release limits.

## Run from source

1. Use a dedicated idle 310P3 on Linux x86-64 with rootless Podman. Tested driver 26.1.1, CANN 9.3.0.P036, vLLM 0.35.0. Build the seven library pairs in [ascend310p-kernels 53cb8385f0d956efd8856aa343c4b97911298fb9](https://github.com/Luoshu-Intelligent-Computing/ascend310p-kernels/blob/53cb8385f0d956efd8856aa343c4b97911298fb9/build/window/README.md).
2. Follow the [offline build recipe](../../../runtime/qwen4_window/README.md) for the OPP, Torch adapter, local image and cache. Export BF, ECO, BANKS, WINDOW_IMAGE and OPP as shown there. Use the locally built 9.3 OPP. For a different image ID, register the equivalent build and export WINDOW_BUILD as described in [BUILD.md](../../../runtime/qwen4_window/BUILD.md).
3. Set DEVICE_ID to your assigned Chip Logic ID from `npu-smi info -m`. The launcher uses a cooperative device lock, checks card idleness and hashes all weight shards. The check reads the full inputs but does not generate tokens. Use UTF-8 stdin. Each launch starts a new process.

```bash
w=runtime/qwen4_window
export OPP_VERSION=9.3
bash "$w/serve-once.sh" w4-long 32 --check
printf '%s' 'Reply with the digit for two plus three.' | bash "$w/serve-once.sh" w4-long 32
bash "$w/serve-once.sh" w4-long 2048 < question.txt
```

## Measurement scope

Natural stops on synthetic retrieval, one observation each. Counts include the stop token. Decode uses intervals between first and last token. The two 96K prompts are distinct. No general quality or version speedup claim.

| Input | Output limit | Generated | TTFT (s) | Decode (token/s) | Result |
|---:|---:|---:|---:|---:|---|
| 81920 | 2048 | 1120 | 91.24 | 15.60 | 60/60, stop |
| 98304 | 512 | 260 | 112.95 | 14.97 | 36/36, stop |
| 98304 | 512 | 260 | 111.49 | 14.97 | 36/36, stop |

Separate ignore-EOS capacity tests completed 81920+2048 and 98304+512 with 2047 and 511 replays and finish reason length. Tokens after EOS were not scored. No 96K+2048. Observed minimum device free memory at 80K: 8306 MB first vs 4960 MB after a 4K request. A later 96K request left as little as 1991 MB sampled. The decode session remains resident. Sampled headroom is not guaranteed.

### Sequential requests: historical OPP 9.1

Each profile ran in its own process in the order 4096, full window, 4096, full window. Short requests stopped naturally at 260 tokens. Long requests ran to the forced limit. The table shows minimum sampled free device memory and peak allocated bytes. D4 cold and D5 sequential tests used different review images with matching long prompt and output token hashes. Both long requests within each profile had identical allocated and reserved peaks. The allocator retained its pool after the short request. The single-slot 96K profile is disabled by default. Select `w4-extended` explicitly and restart the process to change profiles. Measurements cover this serial sequence only.

| Input + output | Cold D4 (MB) | D5 long 1 (MB) | D5 long 2 (MB) | D5 peak allocated (B) |
|---|---:|---:|---:|---:|
| 81920 + 2048 | 8293 | 4920 | 4919 | 38174560256 |
| 98304 + 512 | 5747 | 2132 | 2132 | 40795342848 |

### OPP 9.3: preferred local build

The separate cold run and the four-request sequence used distinct local builds. The same long prompts and generated token IDs matched the reference. The 4096-token requests stopped naturally at 260 output tokens. The full windows used forced length, not quality scoring. During the sequence, the two full requests had zero drift in allocated, reserved, both peaks, KV and index bytes. Device usage returned to 1568 MB after each process exited. Minimum free memory is sampled, not guaranteed. The second short request did not release the pool. Keep 96K opt-in only.

| Input + output | Cold (MB) | 4K (MB) | Full (MB) | 4K (MB) | Full (MB) | Peak allocated (B) |
|---|---:|---:|---:|---:|---:|---:|
| 81920 + 2048 | 8292 | 15175 | 4919 | 4919 | 4919 | 38174560256 |
| 98304 + 512 | 5751 | 15261 | 2131 | 2132 | 2131 | 40795342848 |

## Dependencies and rollback

The pinned base supplies WY. Rebuild the Torch extension and 9.3 OPP locally. 9.1 is a historical reference only; there is no automatic fallback. See [build record and exclusions](../../../runtime/qwen4_window/BUILD.md) and [NOTICE](../../../NOTICE). To roll back, stop the process, remove profile mounts and restore the [first preview](../preview/RUN.md) with its original 4096 limit.
