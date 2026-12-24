# Flash HQ

Based on ACE Music v1 Flash — [ACE Music](https://acemusic.ai) (https://acemusic.ai)  
Unofficial community inference pipeline; not affiliated with TimeDomain, Inc.

Flash HQ generates four candidates from a description, lyrics and a duration. It writes the selected take as a 48 kHz stereo 24-bit WAV, matched to −19 LUFS. The ranking uses the audio you receive. The separate evaluation noise stream belongs to the benchmark only.

## License and attribution

The Python code is licensed under [Apache-2.0](LICENSE-APACHE-2.0.txt). The separate model weights remain subject to the [ACE Music v1 Flash Community License Agreement and Exhibit A Acceptable Use Policy](LICENSE-ACE-COMMUNITY.txt). Read the agreement, including the service and commercial terms, before use. Keep the agreement, [NOTICE](NOTICE) and required visible [ACE Music](https://acemusic.ai) attribution with applicable distributions or interfaces. The package has no checkpoints or training code. Audiobox Aesthetics is used unmodified at inference time under [CC BY 4.0](LICENSE-AUDIOBOX-CC-BY-4.0.txt).

## Run

Use Python 3.12 with an NVIDIA GPU supporting BF16, a matching CUDA build of PyTorch, torchaudio and an accessible nvidia-smi executable. The tested environment, pinned model revisions and artifact SHA-256 values are in [hq_recipe.json](hq_recipe.json). The runtime uses one GPU and parks text encoders in host memory. The CLI waits for 16 GiB free at startup and pauses below 9 GiB or when competing activity reaches 30%. Windows PDH can distinguish other processes. On systems without usable PDH, aggregate nvidia-smi utilization may also pause between your own GPU operations.

Install from the project directory with `python -m pip install .`. With dependencies already present, run `python -m flash_hq` from that directory without installation. The package needs no separate checkout.

```powershell
flash-hq --help
flash-hq --version
flash-hq --accept-ace-license --caption "Acoustic trio, intimate Japanese vocal" `
  --lyrics-file lyrics.txt --language ja --duration 90 --seed 81 --output take.wav
```

The first explicit acceptance is saved locally against the license digest. Alternatively, set `FLASH_HQ_ACCEPT_ACE_LICENSE=1` for the process. Hub downloads honor configured Hugging Face credentials and gates. The allow-list contains only the specified BF16 LM, loop data, DiT, decoder, tokenizer assets, configuration and license files. Audiobox and Whisper use separate pinned snapshots. No credentials are stored by Flash HQ.

For fully offline operation, point to local directories. The root contains LICENSE, LICENSE-APACHE-2.0.txt, config.json, lm/, dit/ and decoder/. An audiobox/ subdirectory is detected automatically. You can specify it separately. Local paths are verified before inference.

```powershell
flash-hq --offline --model-dir D:\models\flash --audiobox-dir D:\models\audiobox `
  --whisper-dir D:\models\whisper --caption "French chanson with brushed drums" `
  --lyrics-file paroles.txt --language fr --duration 90 --seed 42 --output essai.wav
```

Omit the lyrics or use [Instrumental] to rank by PQ alone. For singing, use UTF-8 text with one sung line per line. Bracketed sections are removed for scoring. An explicit language code takes precedence, followed by the LM plan and Whisper language detection. CPU int8 is the default. With `--whisper-device cuda` near-tie candidates may select differently from CPU int8. If forced alignment is unavailable, the entire pool falls back to PQ with a warning. The CLI refuses to overwrite the output file.

## Fixed inference recipe

- BF16 LM, two visits to the shared core, original sampling settings. Decode exactly round(duration × 25) music tokens. Record and suppress early EOS for the fixed grid.
- Full-context E7_window_auto_1p50_100 with seeded full-length noise, 16 midpoint steps and 64 branch evaluations. Reuse layers 0–17, then separately evaluate layers 18–23 with and without the refiner. Parameters remain unchanged. The 880-frame window-owner control is for regression only.
- FP16 decoder, complex spectral overlap-add at 192/48 frames, real DC and Nyquist bins and one FP32 inverse STFT.
- Rank loudness-matched (−16 LUFS) candidates by PQ + 0.25 × mean reference-token log probability for vocals, PQ for instrumentals. Invalid plans, incomplete scores, retries, early EOS and runs of at least 16 repeated tokens follow the fixed rejection order. If all are rejected, take the least severe case, then the highest score, then lowest candidate index.
- Reference alignment has no beam search. At up to 3,000 mel frames, use native features and padding. Through 3,600 frames interpolate to 3,000. Longer input is divided evenly into ceil(F/3520) chunks, each encoded once. The exact maximum long-track frame ratio is 3520/3000 (1.1733 to four decimals). An exact monotone dynamic program optimizes summed token log probabilities within four lines of each proportional boundary. Every alignment input has fewer than 440 tokens. Dense lyrics use reversible subdivisions of the same token stream. The final mean is token-weighted.

## Verified results & scope

No model weights are modified or distributed. Four weight-training approaches (DiT Flow-DPO, DiT segment AWFM+DPO, SpecDecoder Refiner CNN, and LM Suffix LoRA DPOP v1/v2) failed to beat `M1` cleanly end-to-end, so the recipe freezes the official weights and improves output quality purely at inference time. Full tables are in [docs/RESULTS.md](docs/RESULTS.md).

| Verification | Cohort | Key measurement |
| :--- | :--- | :--- |
| `M1` vs official `B0` | 4 initial songs (35.2 s) | `PQ 8.0602 → 8.1245` (`+0.0644`, `3/4`); 20.48 s seam jump `1.3517 → 1.1838` |
| Stage 0-Ext (`S_fast − 4-cand mean`, Noise B) | 12 fresh songs (35.2 s) | `ΔPQ +0.162` (`9/12`), vocal `Δcer_v2 −7.43 pt`, `Δlogp +0.383`, `13.90×` faster than beam-CER selection (`43.3 s` vs `601.6 s`) |
| `C1` regression parity | Stage 0-Ext 48 candidates | `48/48` latents, WAVs, Audiobox scores & `40/40` vocal `logp` bit-exact (`max_abs = 0.0`); `12/12` picks identical |
| `C2` `released − window_owner` | 12 songs × 2 noises | `ΔPQ +0.0077` (`[−0.0325, +0.0506]`), `ΔPLR +0.1845 dB`, `Δhigh_line25 −0.4357 dB` |
| GPU vs CPU Whisper `align` | 40 vocal clips | Spearman `0.99775`, `10/10` identical `S_fast` picks (`CPU int8` remains default) |
| 105.6 s synthetic stitch | 3 stitched vocal clips | Exact DP boundaries `[0, 6, 12, 18]`, `max_abs = 0.0`; swapped-lyrics drop `−2.885` |
| 4-song harness dry-run (Noise B) | 1 ja vocal + 3 instrumental | `M1+S_fast − B0`: `ΔPQ +0.2290` (`4/4`); `S_fast − 4-cand mean`: `+0.1782` (`4/4`); peak reserved VRAM `4.182 GiB` |

**Explicit boundaries:** Stage 0-Ext missed its raw signed `ΔLRA ≥ −0.500 dB` gate by `0.026 dB` (`−0.526 dB`), driven by `t15_clock` rejecting a 12 s quiet-intro outlier (`LRA 20.29 dB`) for `k=1` (`LRA 6.71 dB`, `CER 0.0%`); excluding `t15_clock`, the remaining 11 songs averaged `−0.073 dB` (12-song median `−0.136 dB`). Live generation `>36 s` (including a full 90 s benchmark) and a separate 28-song sealed holdout were not completed; treat `>36 s` runs as experimental.

## Minimal verification

From the source directory with the dependencies available, run `python -B -m unittest discover -s checks -p 'check_*.py'`. The CPU checks use synthetic arrays, small fakes and local metadata. They perform no network requests and require no checkpoints. Use `python -m flash_hq --help` to check the installed entry point's options and attribution.
