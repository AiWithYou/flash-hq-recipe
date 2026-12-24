# Experimental Record & Verification Results

Based on ACE Music v1 Flash — [ACE Music](https://acemusic.ai) (https://acemusic.ai)  
Unofficial community inference pipeline; not affiliated with TimeDomain, Inc.

All results below were measured locally on a single RTX 3090 (BF16 LM/DiT, Python 3.12, Windows x64) with unmodified official weights (`ACE-Music/ACE-Music-V1-Flash@24af681c6be59f85cca8213a898de2e0b854ea04`, upstream code commit `9354d79f0c4bb25ceb14e4a96ebf69d5f9c74c3c`).

Audiobox Aesthetics (`facebook/audiobox-aesthetics@9b1dd8e5df9af7216e836a98974fe3b82c56ded6`, CC BY 4.0) is used unmodified at inference time to rank candidates; no endorsement by Meta is implied. Lyric scoring uses `Systran/faster-whisper-large-v3@edaa852ec7e145841d8ffdb056a99866b5f0a478` (MIT).

---

## 1. Why weights are unmodified

Four independent weight-training approaches were tested and falsified against the `M1` decoding baseline before locking this inference-only recipe:

| Stage | Approach | Key result vs `M1` | Outcome |
| :--- | :--- | :--- | :--- |
| M2 | DiT Flow-DPO LoRA (layers 18–23, 16 songs) | `ΔPQ = +0.0113` (`10/16`, 95% CI `[−0.0026, +0.0259]`); 4/16 stereo correlation violations, 1/16 pre-attack violation; 32-NFE `−0.0214` | Rejected (missed `+0.020` / 12-song gate) |
| M3A | DiT segment-masked AWFM+DPO LoRA (6 valid songs) | Best 50%-scale `C200_h` `ΔPQ = −0.00446` (`[−0.01398, +0.00399]`, `3/6`); all 40 configs below `M1` | Rejected |
| M3B | SpecDecoder residual Refiner CNN (held-out creators) | Log MR-STFT vs static EQ: `−6.57%` (`−8.89%` to `−3.37%`); static EQ component only `2.82%` on `M1` | Rejected (kept `real_endpoints` fix only) |
| M4 | LM Suffix LoRA DPOP (6 valid songs) | Fixed plan+ABC: `+0.0486` PQ (`6/6`), `ΔCER +1.45 pt`; end-to-end new songs: `+0.0029` PQ (`3/6`), `ΔCER +52.53 pt` | Rejected |
| M4B | LM Suffix LoRA DPOP v2 (`λ=100` prefix preservation) | Fixed plan+ABC: `+0.0480` PQ (`4/6`), `ΔCER_med −1.508 pt`; end-to-end new songs: `−0.0456` PQ (`3/6`), `ΔCER_med +1.288 pt`; LM-only stage-limited: `+0.0224` PQ | Rejected |

Variance decomposition during M3B and M4 showed that **81.1%–88.6%** of cross-noise PQ variance originates in the sampled LM music tokens rather than the decoder, and modifying LM weights disrupted upstream plan/ABC generation when running end-to-end.

---

## 2. Inference & decoding baseline (`M1` + `real_endpoints`)

- Initial 4-song comparison (35.2 s, −16 LUFS): official streaming `B0` (`hard16` 128/32) → `M1` (`E7_window_auto_1p50_100`, full-context 64-NFE midpoint with auto-guidance `1.5` on layers 18–23, complex OLA 192/48, FP32 iSTFT):
  - Mean PQ: **`8.0602 → 8.1245` (`+0.0644`)**, `3/4` songs improved (max `+0.1404` acoustic jazz, min `−0.0165` EDM pop).
  - 20.48 s streaming seam jump ratio: `1.3517 → 1.1838` (`−0.1679`).
- M3B contributed **`real_endpoints`**: zeroes the imaginary component of DC (bin 0) and Nyquist (last bin) before iSTFT without forcing the Nyquist real part to zero.

---

## 3. Full-stage Best-of-4 with fast forced alignment (`M5`)

`S_fast = PQ + 0.25 × whisper_lyric_logp` (vocal) or `PQ` (instrumental), where `whisper_lyric_logp` scores target lyrics via `Whisper.align` with **zero beam search** (35.2 s mel linearly interpolated from 3,520 to 3,000 frames).

To remove selection optimism from diffusion noise luck, candidates are ranked on **Noise A** and evaluated after re-decoding all 4 candidates with independent **Noise B**. All intervals are song-level paired bootstrap 95% CIs (50,000 draws, seed `3419`).

### Stage 0B (12 songs, tuning cohort for `0.25`)

- Pre-registered `S_orig` (`PQ − cer_v2_sel`), Noise B `selected − 4-cand mean`: `ΔPQ = +0.064` (`[−0.008, +0.145]`, `9/12`), vocal `Δcer_v2 = −12.03 pt` (`[−18.96, −5.29]`), `Δwhisper_lyric_logp = +0.2741`.
- Cross-noise candidate correlation (demeaned per song): PQ `0.918`, `cer_v2` `0.578`, `whisper_lyric_logp` `0.986`.

### Stage 0-Ext (12 fresh songs, pre-registered out-of-sample test of `S_fast`)

Cohort: 4 Japanese, 4 English, 1 Spanish, 1 French, 2 instrumental (all 35.2 s, full-stage plan + ABC + music from scratch).

| Selector (Noise B, `selected − 4-cand mean`) | Songs | ΔPQ ↑ | PQ wins | Δcer_v2 ↓ (pt) | Δlogp ↑ | ΔCU ↑ | ΔCE ↑ | ΔPC ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`S_fast` (all)** | 12 | **`+0.162`** `[+0.079, +0.251]` | `9/12` | `−7.43` `[−21.44, +8.22]` | **`+0.383`** `[+0.171, +0.676]` | `+0.077` | `+0.102` | `+0.104` |
| `S_fast` (vocal) | 10 | `+0.159` `[+0.061, +0.268]` | `7/10` | `−7.43` | `+0.383` | `+0.065` | `+0.100` | `+0.103` |
| `S_fast` (instrumental) | 2 | `+0.173` | `2/2` | — | — | `+0.135` | `+0.111` | `+0.109` |
| `S_orig` (all) | 12 | `+0.130` `[+0.039, +0.227]` | `8/12` | `−15.44` `[−25.01, −4.43]` | `+0.343` | `+0.076` | `+0.103` | `+0.068` |
| `PQ` only (all) | 12 | `+0.164` `[+0.093, +0.245]` | `11/12` | `−2.36` | `+0.142` | `+0.086` | `+0.171` | `+0.110` |

- **Non-overlapping 9 songs** (also disjoint from Stage 0C): `ΔPQ = +0.163` (`[+0.065, +0.275]`, `7/9`), vocal 7 songs `Δcer_v2 = −13.16 pt`.
- **Pooled 24 songs** (Stage 0B + Stage 0-Ext): pre-registered `S_orig` `ΔPQ = +0.097` (`[+0.036, +0.162]`, `17/24`), `Δcer_v2 = −13.74 pt` (`[−19.83, −7.27]`); `PQ` only `ΔPQ = +0.144` (`23/24`), `Δcer_v2 = −0.30 pt`; exploratory `S_fast` `ΔPQ = +0.133` (`[+0.081, +0.191]`, `20/24`), `Δcer_v2 = −6.92 pt`.
- **Delivered Noise A (`S_fast − k=0`)**: all 12 songs `ΔPQ = +0.196` (`11/12`), `Δcer_v2 = −13.43 pt`, `Δlogp = +0.624`; 11 changed songs `ΔPQ = +0.214` (`11/11`), `Δcer_v2 = −14.92 pt`. (Noise A is optimistically biased on the ranking metric itself because `S_fast` selects on Noise A.)
- **Safety & guards**: `high_line25 = −0.726 dB` (limit `≤ +1.0`), early EOS `0`, `max_run = 2`.
- **LRA result (`13/14` pre-registered gates passed)**: raw mean `ΔLRA = −0.526 dB` (`[−1.709, +0.441]`, selected `3.877` vs mean `4.403 dB`), missing the `≥ −0.500 dB` threshold by `0.026 dB`. The largest single drop was `t15_clock` (`−5.511 dB`), where all 3 selectors unanimously chose `k=1` (`LRA 6.71 dB`, `CER 0.0%`, `PQ 8.421`) over `k=0` (`LRA 20.29 dB` in Noise B / `20.15 dB` in Noise A, containing a 12 s sparse quiet intro and a lyric error). Excluding `t15_clock`, the other 11 songs had `mean ΔLRA = −0.073 dB` and `median ΔLRA = −0.079 dB` (12-song median `−0.136 dB`). Similarly, on `t24_tram` `S_fast` rejected `k=0` (`LRA 11.62 dB`, `logp −1.943`, 24 s without vocals) for `k=1` (`LRA 4.70 dB`, `logp −0.275`).
- **Known limitation (`t18_key`)**: on `t18_key` (ja), `S_fast` selected `k=1` (`PQ_A 7.939`, `logp_A −0.773`, `CER_B 100.0%`) over `k=0` (`PQ_A 7.753`, `logp_A −0.618`, `CER_B 21.0%`) because the `+0.186` PQ gap outweighed `0.25 × 0.155 = 0.039`. Conversely, on `t27_stool` (`k=3`), `CER_B` was `100.0%` despite `logp = −0.421` and clear Japanese singing on listening.
- **Selection latency (CPU int8, 4 vocal candidates mean)**: `S_orig` `601.64 s` → `S_fast` **`43.27 s`** (**`13.90×` faster**, saving `558.37 s`/song).

---

## 4. Standalone `flash_hq` package verification

| Check | Scope | Result |
| :--- | :--- | :--- |
| CPU unit tests | `checks/check_core.py` (normal & `python -O`) | `19/19` passed in both modes; no CUDA init |
| Wheel build | `flash_hq-0.1.0` | `149,527` bytes, zero embedded checkpoints, CLI `--help`/`--version` verified |
| `C1` regression parity | Stage 0-Ext 48 candidates (`window_owner`) | `48/48` latents `max_abs = 0.0`, `48/48` WAV PCM `max_abs = 0.0`, `48/48` Audiobox PQ/CU/CE/PC `max_abs = 0.0`, `40/40` vocal `logp` `max_abs = 0.0`, `12/12` `S_fast` and `S_pq` picks identical |
| `C2` noise equivalence | 12 Stage 0-Ext `k=0` × 2 noises (`released − window_owner`) | `ΔPQ = +0.0077` (`[−0.0325, +0.0506]`, `6/12`), `ΔCU = −0.0131`, `ΔCE = −0.0033`, `ΔPC = +0.0153`, `ΔPLR = +0.1845 dB` (`10/12`), `Δhigh_line25 = −0.4357 dB`, `Δcorr = +0.1439`, `Δflat = −0.0064`, `ΔLRA = −0.2487 dB` |
| GPU vs CPU Whisper `align` | 40 vocal Stage 0-Ext Noise A clips | Spearman `r = 0.99775`, `mean_abs = 0.0147`, `max_abs = 0.0799`; `10/10` vocal songs identical `S_fast` pick (`mean_B_delta_PQ = 0.0`) |
| Long-form synthetic test | 105.6 s stitched track (`t07_cart` + `t12_smoke` + `t15_clock`) | Exact DP boundaries `[0, 6, 12, 18]`, `max_abs = 0.0` vs standalone; swapped-lyrics negative control drop `−2.885` |
| 4-song harness dry-run | Unused `train.json` (`t06_hibachi` [ja vocal] + 3 instrumental, `released`, isolated `B0`) | Noise B `M1+S_fast − B0`: `ΔPQ = +0.2290` (`[+0.0796, +0.3785]`, `4/4`); `S_fast − 4-cand mean`: `+0.1782` (`[+0.1094, +0.2471]`, `4/4`); `M1 k=0 − B0`: `+0.0219` (`[−0.0439, +0.0828]`, `3/4`); active PLR `13.61 → 14.99 dB`; peak reserved VRAM `4.182 GiB`; total GPU wall time `1,306.2 s` |

Note on the 4-song dry-run: because 3 of the 4 unused songs were instrumental and `t06_hibachi` agreed between `S_fast` and `S_pq`, `S_fast` and `S_pq` selected identical takes on that small cohort.

---

## 5. Unverified / out-of-scope

- **No weights are modified or distributed.** Official weights are fetched separately from Hugging Face under the ACE Music v1 Flash Community License Agreement.
- **Length scope:** multi-song end-to-end benchmarks were conducted at **35.2 s**. Chunked alignment for `>36 s` audio is verified by unit tests and the 105.6 s synthetic concatenation test; a live 8-song **90 s** benchmark was not completed. Treat live generation longer than 36 s as experimental.
- **Held-out evaluation:** a separate 28-song sealed holdout was intentionally left unopened when development stopped at the inference-only recipe.
- **Scorer coupling:** Audiobox PQ is used both to rank candidates (Noise A) and as a primary metric on Noise B; Noise B controls for diffusion-noise luck, not evaluator bias. Human large-sample blind listening and prompt-adherence metrics (e.g., CLAP) were not run.
