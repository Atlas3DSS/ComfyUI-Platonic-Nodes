# ComfyUI-Platonic-Nodes (Exp 12 Alpha `t == 0` — ComfyUI `0.45.0+` V3 Native)

> **Install 1 repo. Get the whole atomic Platonic stack (`Tokenizer -> TEs & VAEs & Bullion Priors -> Atlas Ears / Whisper -> Platonic TTS -> Music Audio-VAE`) with SHA-256-pinned Hugging Face auto-downloads, Build-Your-Own offline tools, and zero hidden API calls.**

---

## SHOW & TELL — EVERY NODE: WHO, WHAT, WHERE, WHY, HOW, & WHAT FAILS

### Stage 1 — `PlatonicTokenizerEncode` (`Atlas3DSS/gutenbergs-manifold`)
![Stage 1 Tokenizer Flow](demos/gifs/stage1_tokenizer_flow.gif)

- **Who:** ML builders & ComfyUI workflow authors who want lossless, zero-VRAM linguistic routing (`or`/`either`/`nor`) before Text Encoders.
- **What:** Encodes UTF-8 bytes with `H(Z|X) = 0` exact bijection (`0` byte errors on `240` multilingual/code slices) and exposes live `bytes_per_token` + mode split diagnostics.
- **Where:** `ComfyUI` category `Platonic/1_Tokenizer` -> atomic repo [`Atlas3DSS/gutenbergs-manifold`](https://github.com/Atlas3DSS/gutenbergs-manifold) -> HF [`Atlas3D/platonic-tokenizers`](https://huggingface.co/Atlas3D/platonic-tokenizers).
- **Why:** Standard flat BPE duplicates case/morphology in GPU VRAM; factoring exposes exactly what is root vs structural anchor vs raw byte escape.
- **How:** Wire any prompt string into `PlatonicTokenizerEncode` -> inspect `diagnostics_json` + token tuples.
- **WHAT FAILS (Honest `t == 0` Boundary):** Pure-ASCII stem lexicons push Greek/Arabic/CJK text to `39.2%` `nor` raw-byte fallback (`3.14 B/tok`), and `Qwen3.5-0.8B` 1024D token embeddings do **not** compress below `r <= 96` without `>5%` k-NN distortion (`H1_G3 = FLOP`). Unbalanced `sqrt(act_rms)` AWQ fails; **balanced `sqrt(act_rms/w_rms)` AWQ passes (`H1_G2 = PASS`)**.

---

### Stage 2 — `PlatonicLoadBullionPrior`, `PlatonicBuildBullionPrior`, & `PlatonicFlatProjectionGate` (`Atlas3DSS/platonic-te-vae`, `Atlas3DSS/gutenbergs-slide-deck`, `Atlas3DSS/frm-tools`)
![Stage 2 Flat Projection Gate & Bullion Maps](demos/gifs/stage2_flat_proj_gate_and_bullion.gif)

- **Who:** ComfyUI prompt/style/ControlNet artists & TE engineers who want tiny local Sparse Priors (`.bullion`) AND want to build their own without guessing whether a low-rank projection actually works.
- **What:** Auto-downloads SHA-256-pinned starter `.bullion` cards (`gutenberg27_r1..r24.bullion`, `prosody_style_starter.bullion`), lets users build custom `.bullion` cards offline (`PlatonicBuildBullionPrior`), and gates every projection with `PlatonicFlatProjectionGate` (`rel_l2`, phantom edges, crossings, Belnap `[00]`/`[11]` zero-drift veto).
- **Where:** `Platonic/2_TE_VAE_Priors` -> [`Atlas3DSS/platonic-te-vae`](https://github.com/Atlas3DSS/platonic-te-vae) + [`Atlas3DSS/frm-tools`](https://github.com/Atlas3DSS/frm-tools) -> HF [`Atlas3D/platonic-priors-starter`](https://huggingface.co/Atlas3D/platonic-priors-starter) & [`Atlas3D/platonic-te-vae`](https://huggingface.co/Atlas3D/platonic-te-vae).
- **Why:** Flat 1D/2D/4D embeddings silently hallucinate fake neighbors (`72.5%` phantom edges at `r=1` on Gutenberg 27 authors!). The gate proves *before* generation whether your prior preserves topology or collapses.
- **How:** Pick a starter `.bullion` in `PlatonicLoadBullionPrior` (or feed your own vectors into `PlatonicBuildBullionPrior`) -> pipe through `PlatonicFlatProjectionGate` -> only steer when verdict is `PASS_ROUNDTRIP` (`0.0` drift on `[00]`/`[11]`).
- **WHAT FAILS (Honest `t == 0` Boundary):** (1) Flat `r=1..8` on Gutenberg 27 authors fails (`15.7%–72.5%` phantom; first `PASS` is **`r=16`**); (2) 24 orthogonal concepts in `Qwen3.5-4B` need `r > 20` (`H2_COND_G1 = FLOP`); (3) **Unbalanced `sqrt(act_rms)` AWQ blew up `bge-small` MSE `-912%`** (`H2_G3a = FLOP`) — always use balanced `sqrt(act_rms/w_rms)`; (4) Isotropic random noise is intentionally vetoed (`84.2%` phantom -> `REJECT_PROJECTION_ARTIFACT`).

---

### Stage 2B — `PlatonicNogoodFleaRadioTuner` (`Atlas3DSS/platonic-dit-vit-laces`)
![Stage 2B Nogood-Flea Radio Tuner](demos/gifs/stage2b_nogood_flea_radio_tuner.gif)

- **Who:** DiT/ViT & ComfyUI artists who want surgical negative prompting without wrecking their positive prompt, plus a static preset explorer (`demos/radio_tuner_ui.html`, pre-recorded Exp 12 S2B KPIs) across **Size × Quant** tiers (`nano/small/base` × `Weyl-A2 3.25/3.50 bpw eff. / Balanced AWQ INT4 4.25 bpw / FP8 8.0 bpw / BF16 16.0 bpw`).
- **What:** **Prompt-to-Nogood-Flea Maker** (`840 B` / `0.82 KB` INT4 `.ngflea` sparse subspace pruning: `100.0%` nogood suppression + `99.99%` target preservation vs naive CFG `31.05%`!) + **Löwdin (1950) Symmetric NRAM** (`erank 2.87 -> 5.91` at `0.874` cosine vs Gram-Schmidt `0.365`) + **4-State Monkey-Ball Ratchet** (`00_neither` `0.0` drift / `10_greedy_flea` / `01_nogood_flea` / `11_both_ratchet`) + **Pre-1999 World Art Theory** (Dow 1899 Notan, Arnheim 1954 balance, Munsell/Itten/CIELAB harmony, Birkhoff/Berlyne inverted-U, Fedorov/Grünbaum symmetry).
- **Where:** `Platonic/2_TE_VAE_Priors` -> [`Atlas3DSS/platonic-dit-vit-laces`](https://github.com/Atlas3DSS/platonic-dit-vit-laces) -> HF [`Atlas3D/platonic-dit-vit-laces`](https://huggingface.co/Atlas3D/platonic-dit-vit-laces) | Interactive UI: [`demos/radio_tuner_ui.html`](demos/radio_tuner_ui.html).
- **Why:** Naive negative-prompt subtraction bleeds `68.95%` of correlated positive target energy; orthogonal sparse-pruning micro-fleas delete ONLY the nogood subspace in `O(d*r)` ops.
- **How:** Pick a Monkey-Ball mode (`00/10/01/11`), tune the FM radio preset (`FM 88.1` gentle -> `FM 101.7` surgical lock), and select your ViT/DiT/VAE/TE Size × Quant tier.
- **WHAT FAILS (Honest `t == 0` Boundary):** Without spatial-autocorrelation gating, isotropic white noise tricked raw bilateral symmetry (`0.580` vs classical `0.706` — fixed in `platonic_dit_vit_laces/art_theory_pre1999.py` via spatial coherence gating so Notan beats both flat & noise by `>0.20`).

---

### Stage 3 — `PlatonicAtlasEarsVADAndAlign` (`Atlas3DSS/atlas-ears`)
![Stage 3 Atlas Ears VAD & 4-Atom Aligner](demos/gifs/stage3_ears_vad_and_4atom_aligner.gif)

- **Who:** Audio/video/TTS creators needing zero-hallucination speech gating and millisecond subtitle/lip-sync boundaries without loading heavy GPU aligners.
- **What:** Deterministic 0-ML 300–3400 Hz spectral/modulation VAD (`160/160 = 100.0%` non-speech abstention across Atlas Ears & Kaggle Brute controls, `0/160` hallucinations!) + 4-Atom Vocal-Physics Viterbi DP Forced Aligner (`8.11 ms` MAE vs `16.22 ms` RMS & `52.00 ms` uniform!) + zero-pickle 45M Apache-2.0 RoPE Conformer weights on HF.
- **Where:** `Platonic/3_Whisper_AtlasEars` -> [`Atlas3DSS/atlas-ears`](https://github.com/Atlas3DSS/atlas-ears) -> HF [`Atlas3D/atlas-ears`](https://huggingface.co/Atlas3D/atlas-ears).
- **Why:** Un-VADed Whisper hallucinates on `80/80 (100%)` non-speech clips (silence, flutes, chords, noise), and uniform/energy subtitle splits slice right through stressed vowels.
- **How:** Connect any ComfyUI `AUDIO` output -> `PlatonicAtlasEarsVADAndAlign` -> receive `speech_detected` boolean + `10 ms` frame boundaries JSON.
- **WHAT FAILS (Honest `t == 0` Boundary):** Loading FP32 weights directly to GPU before `.to(bfloat16)` spiked peak VRAM to `356 MB` (`H3_G1b = FLOP` — fixed in loader by casting on CPU first -> `181 MB` = `32.4%` Whisper); under extreme noise (`<= +5 dB` SNR) un-denoised ASR still collapses (logged in Kaggle `T7`).

---

### Stage 4 — `PlatonicTTSLedgerAndMaster` (`Atlas3DSS/platonic-tts`)
![Stage 4 Platonic TTS .kkvz & v7 Mastering](demos/gifs/stage4_tts_kkvz_slerp_v7.gif)

- **Who:** ComfyUI voice/narration/dubbing creators tired of `522 KB` unverified `.kkv` dumps, mispronounced names/terms, norm-bloated voice blends, and clipped TTS outputs.
- **What:** Full independent fork of `DJZ-KokoroTTS` (MIT) + clean-room Apache-2.0 PanPhon-24 TTS (`224 KB` INT4 skeleton + `0.59 KB` speaker Fleas): 2-bit `.kkvz` voice cartridges (`179x` smaller at `01_balanced`, `min_cos=0.999919`, 1-bit tamper -> `TIER_3_WALL_TOUCH`), norm-conserved SLERP & 2–4 voice Fréchet barycenter (`<1e-6` relative norm error per `platonic_tts/kokoro_manifold_core.py:192`), deterministic `PronunciationLedger`, and `-3.5 dBTP` v7 harmonic mastering (`+1.03 dB` formant SNR over v5, `0` clipped samples).
- **Where:** `Platonic/4_Platonic_TTS` -> [`Atlas3DSS/platonic-tts`](https://github.com/Atlas3DSS/platonic-tts) -> HF [`Atlas3D/atlas-tts`](https://huggingface.co/Atlas3D/atlas-tts) & [`Atlas3D/platonic-tts-voices`](https://huggingface.co/Atlas3D/platonic-tts-voices).
- **Why:** Fixes pronunciation pain points deterministically (`Name => phonetic-guide`) with auditable SHA-256 ledgers and guarantees broadcast-safe zero-clipping `AUDIO`.
- **How:** Enter script + `term => pronunciation` rules -> optional `AUDIO` input -> get safe sentence chunks + `ledger_sha256` + `-3.5 dBTP` mastered `AUDIO`.
- **WHAT FAILS (Honest `t == 0` Boundary):** `.kkvz` `00_compact` (`r=2`) drops faint micro-prosody on highly eccentric voices (use `01_balanced` `r=4` or `11_lossless`); `r=1` rank collapse fails `flat_projection_gate` (`51.4%` phantom edges); live Kokoro ONNX runtime is an optional dependency (`pip install kokoro-onnx`).

---

### Stage 5 — `PlatonicMusicVAERoundtrip` (`Atlas3DSS/platonic-music-vae`)
![Stage 5 Music Audio-VAE & Scalar RMS Limiter](demos/gifs/stage5_music_ohc_vae.gif)

- **Who:** ComfyUI audio/music builders working with ACE-Step / Stable Audio / AudioLDM / YuE `AUDIO <-> LATENT` pipelines.
- **What:** ComfyUI `0.45.0`-compliant `AUDIO <-> LATENT{"samples"} <-> AUDIO` 48 kHz 128-bin HTK-Mel spectral round-trip paired with a scalar RMS gain compressor + `-3.5 dBTP` `tanh` soft limiter (`16,716 -> 0` clipped samples, spectral neighborhood round-trip verified at `r=16`; note: stores unquantized STFT phase separately in the latent dict during round-trip).
- **Where:** `Platonic/5_Music_VAE` -> [`Atlas3DSS/platonic-music-vae`](https://github.com/Atlas3DSS/platonic-music-vae) -> HF [`Atlas3D/platonic-music-vae`](https://huggingface.co/Atlas3D/platonic-music-vae).
- **Why:** Uncollared polyphonic mixes clip harshly (`16,716` samples) and fold high-frequency aliasing (`> 12 kHz`) straight into audio VAEs.
- **How:** Wire any `AUDIO` -> `PlatonicMusicVAERoundtrip` -> get ComfyUI `LATENT` (`samples` `[1, 128, T']`) + zero-clip mastered `AUDIO`.
- **WHAT FAILS (Honest `t == 0` Boundary):** Squashing 128-bin HTK-Mel frames below `r < 16` fails `flat_projection_gate`; this alpha node is a deterministic spectral-DCAE breadboard (learned diffusion music backbone plugs into the exact same `LATENT{"samples"}` seam next).

---

## MURP IN THE MIDDLE — 5-MINUTE PRACTITIONER QUICKSTART

### 1. Install ONE ComfyUI Repo (ComfyUI `>= 0.45.0`)
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Atlas3DSS/ComfyUI-Platonic-Nodes.git
cd ComfyUI-Platonic-Nodes
pip install -e ".[all]"   # or pick atomic extras: .[tokenizer], .[te], .[asr], .[tts], .[music]
```

### 2. Run ALL 9 Nodes Locally (Zero APIs, Offline Verification)
```bash
COMFYUI_ROOT=/path/to/ComfyUI python3 -B demos/run_all_node_demos.py
COMFYUI_ROOT=/path/to/ComfyUI python3 -B -m unittest discover -s tests -v
sha256sum --strict -c SHA256SUMS.txt
```
- Drag-and-drop starter workflow: [`demos/workflows/platonic_5stage_alpha_workflow.json`](demos/workflows/platonic_5stage_alpha_workflow.json)
- Build your own `.bullion` prior offline (CLI):
```bash
platonic-bullion-build --input-json my_vectors.json --rank 4 --out my_prior.bullion
```
- Air-gapped / offline mode: set `HF_HUB_OFFLINE=1` -> missing artifacts fail closed with zero network calls; any 1-byte tampered local artifact fails SHA-256 verification before load.

---

## VIK IN THE BASEMENT — FORMAL RECEIPTS, HF PINS & EXP 12 ALPHA `t == 0` SCOREBOARD

- **Epistemic Prior:** `M01` Assume-Crap (`S = 0`), `certifies_zero_unknowns: false`.
- **Master Pre-Registration SHA-256 (`0444`):** `ff15bf9f94ca4e9085dc886c2ad89b2bc9dbff31a0f06227f49dbd754f583670`
- **ComfyUI Registry & Security Gates:** `comfy_entrypoint()` + `ComfyExtension` + `io.ComfyNode` (`list[Input]`/`list[Output]`, `0` V1 `NODE_CLASS_MAPPINGS`, `0` `eval`/`exec`/`os.system`/`shell=True`, `allow_pickle=False`, `0` import-time network/pip installs).

### Phase A — Pinned Hugging Face Artifacts (`manifests/hf_models.json`, 0 Mismatches)

| Stage | HF Repo | Pinned Commit SHA | Files | ComfyUI `folder_key` |
|---|---|---|---:|---|
| Stage 1 | [`Atlas3D/platonic-tokenizers`](https://huggingface.co/Atlas3D/platonic-tokenizers) | `d6cd7728901b` | `2` | `platonic_tokenizers` |
| Stage 2 | [`Atlas3D/platonic-priors-starter`](https://huggingface.co/Atlas3D/platonic-priors-starter) | `06098d286b67` | `8` | `platonic_priors` |
| Stage 2 | [`Atlas3D/platonic-te-vae`](https://huggingface.co/Atlas3D/platonic-te-vae) | `0c77ca1bae4d` | `4` | `text_encoders` |
| Stage 3 | [`Atlas3D/atlas-ears`](https://huggingface.co/Atlas3D/atlas-ears) | `71e20af48f6a` | `6` | `whisper` |
| Stage 4 | [`Atlas3D/atlas-tts`](https://huggingface.co/Atlas3D/atlas-tts) | `56198babd939` | `6` | `tts` |
| Stage 4 | [`Atlas3D/platonic-tts-voices`](https://huggingface.co/Atlas3D/platonic-tts-voices) | `e8a56f7e0a7b` | `6` | `platonic_voices` |
| Stage 5 | [`Atlas3D/platonic-music-vae`](https://huggingface.co/Atlas3D/platonic-music-vae) | `021592c11c06` | `3` | `audio_encoders` |
| Stage 2 | [`Atlas3D/platonic-dit-vit-laces`](https://huggingface.co/Atlas3D/platonic-dit-vit-laces) | `2187aaed363d` | `4` | `platonic_priors` |

### Exp 12 Alpha `t == 0` 3-Host / 9-GPU Breadboard Scoreboard (`11/11` Exit 0 | `22/32 PASS`, `10/32` Honest FLOPs)

| Experiment ID | Silicon | Pass/Total | Gates |
|---|---|---|---|
| `EXP12-GYM-DIAL-AUDIT-01` | `cpu` | `2/2` | `{"GYM_G1_650_baseline_oracle_100_null_0": "PASS", "GYM_G2_7_new_exp12_dials_oracle_100_null_0": "PASS"}` |
| `EXP12-S1-TOK-01` | `Tesla V100-PCIE-32GB` | `2/3` | `{"H1_G1_lossless_bijection_multilingual_ood": "PASS", "H1_G2_damped_awq_beats_rtn_on_real_embed": "PASS", "H1_G3_flat_proj_gate_separates_collapse_vs_pass": "FLOP"}` |
| `EXP12-S2-BULLION-LT3-01` | `Tesla V100-PCIE-32GB` | `1/3` | `{"H2_G2_lt3_damped_awq_eliminates_or_cuts_drop": "PASS", "H2_G2_zero_drop_strict": "FLOP", "H2_G1_byo_bullion_sha_and_gate_emitted": "FLOP"}` |
| `EXP12-S2-TE-COND-01` | `Tesla V100-PCIE-32GB` | `1/2` | `{"H2_COND_G1_flat_1d_2d_rejected_higher_passes": "FLOP", "H2_COND_G2_belnap_00_11_exact_zero_drift": "PASS"}` |
| `EXP12-S2-TE-VAE-AWQ-01` | `Tesla V100-PCIE-32GB` | `2/3` | `{"H2_G3a_damped_awq_beats_rtn_on_real_te": "FLOP", "H2_G3b_te_awq_passes_flat_proj_roundtrip": "PASS", "H2_G3c_structured_passes_and_isotropic_vetoed": "PASS"}` |
| `EXP12-S2B-DIT-VIT-LACE-ART-01` | `Tesla V100-PCIE-32GB` | `3/4` | `{"LACE_G1_vl_nogood_orthog_suppression": "PASS", "LACE_G2_nram_dedup_prevents_concept_collapse": "PASS", "LACE_G3_pre1999_art_theory_discriminates_real_vs_pathological": "FLOP", "LACE_G4_belnap_00_11_zero_drift": "PASS"}` |
| `EXP12-S3-EARS-FLEA-AWQ-01` | `Tesla V100-PCIE-32GB` | `2/3` | `{"H3_G2a_3of3_unseen_langs_lifted_under_32kb": "PASS", "H3_G2b_damped_awq_beats_rtn_3of3": "PASS", "H3_G2c_flat_proj_gate_rejects_r1_passes_r4": "FLOP"}` |
| `EXP12-S3-EARS-V4-VAD-01` | `NVIDIA GeForce RTX 3090` | `2/3` | `{"H3_G1a_ae1_fix_0ml_vad_plus_ears_ge_98p75_both_sets": "PASS", "H3_G1b_clean_panphon_pass_and_vram_under_40pct_whisper": "FLOP", "H3_G3_4atom_aligner_beats_uniform_and_rms": "PASS"}` |
| `EXP12-S4-MOUTH-TTS-V7-01` | `NVIDIA GeForce RTX 4090` | `3/3` | `{"H4_G2a_kkvz_balanced_cos_and_1bit_tamper_fail_closed": "PASS", "H4_G2b_slerp_norm_conserved_and_frechet_and_ledger": "PASS", "H4_G1_v7_harmonic_vocoder_beats_v5_v6_with_zero_clip": "PASS"}` |
| `EXP12-S4-QWEN3TTS-FLEA-01` | `Tesla V100-PCIE-32GB` | `1/3` | `{"H4_QWEN3TTS_G1_damped_awq_beats_rtn_all_layers": "FLOP", "H4_QWEN3TTS_G2_geodesic_norm_conserved_vs_legacy_drift": "PASS", "H4_QWEN3TTS_G3_flat_proj_gate_identifies_collapse_vs_pass": "FLOP"}` |
| `EXP12-S5-MUSIC-VAE-01` | `Tesla V100-PCIE-32GB` | `3/3` | `{"H5_G1a_comfy_audio_vae_contract_and_zero_clip": "PASS", "H5_G1b_ohc_cuts_hf_clipping_distortion_vs_flat": "PASS", "H5_G1c_flat_proj_gate_spectral_roundtrip": "PASS"}` |

### Classical Pre-1999 Mathematical Lineage (Zero Math-Washing)
- Leaf peeling / 2-core: Karp & Sipser (1981), Seidman (1983), Pittel–Spencer–Wormald (1996), Ye (2026).
- Projection rigidity & mirror-twin anchors: Tutte (1963), Hall (1970), Laman (1970), Sims (1970), McKay (1981), Crippen & Havel (1988), Hendrickson (1992), Connelly (1993).
- Symmetric orthogonalization, subspace pruning & world art theory: Löwdin (1950), Dow (1899, Notan), Arnheim (1954, visual balance), Munsell (1905) / Itten (1961) / CIE (1976, CIELAB harmony), Birkhoff (1933) / Berlyne (1971, inverted-U aesthetic complexity), Fedorov (1891) / Grünbaum & Shephard (1987, wallpaper/girih symmetry).

### Limitations & PVF Kill Predicates
- **`certifies_zero_unknowns: false`.** Local unit tests (`tests/test_comfyui_platonic_v3.py`) verify V3 node schema compliance, offline fail-closed SHA-256 tamper rejection, and synthetic fixture round-trips; full live ComfyUI GUI canvas execution and real user audio/diffusion workloads are outside unit-test scope.
- `demos/radio_tuner_ui.html` displays static pre-recorded Exp 12 S2B preset metrics and manifest quant-tier specs, not live inference outputs.
- **PVF Kill Predicates:** Falsified if (a) any V3 node fails `comfy_entrypoint()` schema/execution checks or allows `allow_pickle=True`, (b) any 1-byte tampered HF artifact passes `resolve_pinned_artifact()`, (c) `HF_HUB_OFFLINE=1` triggers any network call, or (d) any advertised quant tier omits per-group scale overhead in `manifests/hf_models.json`.
