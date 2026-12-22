# How long should one change take?

22 December 2026 · [Open Orla Studio](http://127.0.0.1:8894/lab/tree/Orla%20Studio.ipynb) · [Local setup](../../notebooks/README.md) · [Saved measurements](h3-timing.json)

**Choose Fast draft while changing wording.** Use Reference for checking the composition at the model's usual scale. Use Detail once a candidate deserves a native face, finger and cover check. The noise grid changes with resolution. Keep the seed and inputs fixed, then recheck identity and pose on the larger image. A promising draft is insufficient for approval.

| Studio choice | Output | Image tokens | Measured A40 time |
| --- | ---: | ---: | ---: |
| Fast draft | 1,664 × 2,496 | 4,056 | Unmeasured. The two-minute planning allowance is provisional. |
| Reference | 3,328 × 4,992 | 16,224 | 88–108 s across the three smaller controls |
| Detail | 5,632 × 8,448 | 46,464 | 250–330 s across their larger counterparts |

### Isolate resolution

The [replay](h3_timing.py) reads each complete ComfyScript graph. It removes width, height and the save name and requires every other setting, including the prompt, plus all ordered reference hashes to match within a pair. It verifies both returned images and both model locks. These are historical single runs on one A40. Warm caches and load may vary.

| Same inputs and sampler within each row | 16.61 MP | 47.58 MP | Elapsed ratio |
| --- | ---: | ---: | ---: |
| Two references, LCM | 102.301 s | 249.571 s | 2.44× |
| One reference, Euler | 87.588 s | 273.526 s | 3.12× |
| One reference, spectral + texture | 108.470 s | 329.930 s | 3.04× |

Five additional A40 three-reference LCM edits at Detail took 290.217–318.763 s, median 303.787 s. Their inputs and prompts varied. This group helps plan a job. It cannot isolate the cost of the third reference. At the observed $0.615/h including disk, that median represents about $0.052 of execution. [Setup, transfers and time spent inspecting](POSE.md#which-gpu-fits-the-current-graph) can more than double the total. The A100 observations used different prompts and references.

### What the clock measures

[Our timer](h3.py#L106-L145) runs from submission to verification and moving the file. It includes queuing, any in-graph loading or offload, conditioning, sampling, VAE decode, saving the PNG and polling at three-second intervals. It excludes initial provisioning, installation, transfer in both directions and the final digest. In Studio, review the recorded setup, upload, render, download and local validation times separately. Setup is shared between takes on one pod. Check the [rental ledger](pod_spend.py) for the actual billable interval.

[MiniMax's launch page](https://www.minimax.io/blog/minimax-h3-image) discusses 4,096². Its [latency table](https://file.cdn.minimax.io/public/h3-image-latency-en-179432-chart-84447a58.png?x-oss-process=image/format,webp) reports 21.4 s standard and 14.4 s high-speed medians for three references at that scale. The [SGLang benchmark](https://docs.sglang.io/cookbook/diffusion/MiniMax/MiniMax-H3-Image#measured-text-to-image-summary) uses different hardware, precision, runtime and timing boundaries. Its very fastest cases are warm text generation on multiple B300s. The [reference implementation](https://github.com/MiniMax-AI/MiniMax-H3-Image#sizes) targets roughly 16 MP.

The [32-pixel target stride](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image#model-architecture) gives 2.84× as many output tokens at Detail as 4,096². [Conditioning](https://github.com/Comfy-Org/ComfyUI/blob/1d52500c4fc7e10521c0dca67363dacf8f90a913/comfy_extras/nodes_minimax_h3.py#L721-L775) also processes appearances through two paths. The signed sheet, pose and small face crop on Revised contribute another 6,496 image tokens after scaling. The [decoder](https://github.com/Comfy-Org/ComfyUI/blob/1d52500c4fc7e10521c0dca67363dacf8f90a913/comfy/ldm/minimax/vae.py#L679-L816) uses overlapping tiles. These are internal to one generation. Larger images add real work even with six sampler steps.

The three weight files total 45.904 GiB. One A40 sample during step five showed 48,222 MiB occupied and 100% utilisation. Memory occupancy includes allocations held for reuse. The archived runs do not separate attention, CPU offload, encoding, decoding and compression. Do not assign a time to any one of these from that sample.

### Offline check

Keep the original private `.cache/body83/turn` and `.cache/body83/realism` outputs. There are no new requests.

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_timing.py --check
```
