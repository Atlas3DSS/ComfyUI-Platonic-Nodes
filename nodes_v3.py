from __future__ import annotations
import json
import pathlib
import sys
from typing import Any

import numpy as np

from .registry import load_hf_manifest, resolve_pinned_artifact


def _try_import_io():
    try:
        from comfy_api.v0_0_2 import ComfyExtension, io  # type: ignore
        return ComfyExtension, io
    except ImportError:
        from comfy_api.latest import ComfyExtension, io  # type: ignore
        return ComfyExtension, io


def _ensure_local_atomic_paths() -> None:
    dev = pathlib.Path(__file__).resolve().parent.parent
    for name in ("gutenbergs-manifold", "frm-tools", "platonic-te-vae", "atlas-ears", "platonic-tts", "platonic-music-vae", "platonic-dit-vit-laces", "platonic-ddb-opcode-pop"):
        cand = dev / name
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))


def build_extension_classes():
    ComfyExtension, io = _try_import_io()

    class PlatonicTokenizerEncode(io.ComfyNode):
        @classmethod
        def define_schema(cls) -> io.Schema:
            return io.Schema(
                node_id="PlatonicTokenizerEncode",
                display_name="Platonic Stage 1: Tokenizer Encode (H(Z|X)=0)",
                category="Platonic/1_Tokenizer",
                description="Lossless Gutenberg's Manifold tokenizer with routing diagnostics (or/either/nor).",
                inputs=[io.String.Input("text", multiline=True, default="Platonic Nodes v3 alpha.")],
                outputs=[
                    io.String.Output(display_name="tokens_json"),
                    io.String.Output(display_name="diagnostics_json"),
                ],
            )

        @classmethod
        def execute(cls, text: str) -> io.NodeOutput:
            _ensure_local_atomic_paths()
            import gutenbergs_manifold as gm

            raw = text.encode("utf-8")
            tok = gm.GutenbergsManifoldTokenizer()
            tuples = tok.encode(raw)
            modes = {"or": 0, "either": 0, "nor": 0}
            for t in tuples:
                modes[tok.mode_of(t[0])] += 1
            dec = tok.decode(tuples)
            diag = {
                "n_bytes": len(raw),
                "n_tokens": len(tuples),
                "bytes_per_token": round(len(raw) / max(len(tuples), 1), 4),
                "modes": modes,
                "lossless_exact": dec == raw,
            }
            return io.NodeOutput(json.dumps(tuples), json.dumps(diag, indent=2))

    class PlatonicFlatProjectionGate(io.ComfyNode):
        @classmethod
        def define_schema(cls) -> io.Schema:
            return io.Schema(
                node_id="PlatonicFlatProjectionGate",
                display_name="Platonic Stage 2: Flat Projection Gate (Round-Trip Audit)",
                category="Platonic/2_TE_VAE_Priors",
                description="Audits a flat/low-rank projection via frm-tools verify_projection_roundtrip (rel_l2, phantom edges, Belnap verdict).",
                inputs=[
                    io.String.Input("vectors_json", multiline=True, default="[[-1.2609,0.0768,-0.3174,-1.1588],[-0.3193,-0.8909,-1.7225,0.0549],[-0.6428,0.0046,-0.2283,0.2044],[-0.253,-2.1684,1.3934,-0.7995],[1.345,-0.135,-1.6242,1.1701],[-1.4499,-0.2864,-1.0105,0.4091],[0.1868,0.1634,-0.1568,0.1836],[-1.2654,-1.6711,0.1553,-1.7044],[-0.8766,0.4221,1.2259,1.5664],[0.6891,0.0412,0.6384,1.1805],[0.1984,-0.4284,-0.3631,-0.3721],[1.7643,-0.6229,2.0131,-1.3766]]"),
                    io.Int.Input("rank", default=4, min=1, max=64),
                ],
                outputs=[
                    io.String.Output(display_name="verdict"),
                    io.String.Output(display_name="report_json"),
                ],
            )

        @classmethod
        def execute(cls, vectors_json: str, rank: int) -> io.NodeOutput:
            _ensure_local_atomic_paths()
            from frm_tools.functionals import flat_projection_gate as fpg

            mat = np.array(json.loads(vectors_json), dtype=np.float64)
            k = max(1, min(3, len(mat) - 1))

            def knn(m):
                u = m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-8)
                sim = np.round(u @ u.T, 12)
                np.fill_diagonal(sim, -2.0)
                return sorted({(min(i, int(j)), max(i, int(j))) for i in range(len(m)) for j in np.argsort(-sim[i], kind="stable")[:k]})

            mu = mat.mean(0, keepdims=True)
            U, S, Vt = np.linalg.svd(mat - mu, full_matrices=False)
            r = min(rank, len(S))
            proj = U[:, :r] * S[:r]
            rec = mu + proj @ Vt[:r, :]
            rt = fpg.verify_projection_roundtrip(
                knn(mat), proj.tolist(), edges_reconstructed=knn(rec),
                coords_flat=mat.tolist(), coords_reconstructed=rec.tolist(),
            )
            return io.NodeOutput(str(rt["verdict"]), json.dumps(rt, indent=2))

    class PlatonicLoadBullionPrior(io.ComfyNode):
        @classmethod
        def define_schema(cls) -> io.Schema:
            man = load_hf_manifest()
            prior_files = [f["filename"] for f in man["repos"]["Atlas3D/platonic-priors-starter"]["files"] if f["filename"].endswith(".bullion")]
            return io.Schema(
                node_id="PlatonicLoadBullionPrior",
                display_name="Platonic Stage 2: Load HF Bullion Sparse Prior",
                category="Platonic/2_TE_VAE_Priors",
                description="Auto-downloads & SHA-256-verifies a pinned Atlas3D/platonic-priors-starter .bullion card.",
                inputs=[
                    io.Combo.Input("bullion_file", options=prior_files, default=prior_files[0]),
                    io.Boolean.Input("auto_download", default=True),
                ],
                outputs=[io.String.Output(display_name="bullion_json")],
            )

        @classmethod
        def execute(cls, bullion_file: str, auto_download: bool) -> io.NodeOutput:
            p = resolve_pinned_artifact("Atlas3D/platonic-priors-starter", bullion_file, auto_download=auto_download)
            return io.NodeOutput(p.read_text(encoding="utf-8"))

    class PlatonicBuildBullionPrior(io.ComfyNode):
        @classmethod
        def define_schema(cls) -> io.Schema:
            return io.Schema(
                node_id="PlatonicBuildBullionPrior",
                display_name="Platonic Stage 2: Build-Your-Own Bullion Prior (Offline)",
                category="Platonic/2_TE_VAE_Priors",
                description="Builds a local SHA-256-sealed .bullion sparse prior card from user vectors with zero API calls.",
                inputs=[
                    io.String.Input("labeled_vectors_json", multiline=True, default='{"a":[1,0,0,0],"b":[0,1,0,0],"c":[0,0,1,0],"d":[0,0,0,1]}'),
                    io.Int.Input("rank", default=2, min=1, max=64),
                ],
                outputs=[
                    io.String.Output(display_name="bullion_json"),
                    io.Float.Output(display_name="rel_l2"),
                ],
            )

        @classmethod
        def execute(cls, labeled_vectors_json: str, rank: int) -> io.NodeOutput:
            _ensure_local_atomic_paths()
            from platonic_te_vae import build_bullion_card

            raw = json.loads(labeled_vectors_json)
            labels = sorted(raw.keys())
            mat = np.array([raw[k] for k in labels], dtype=np.float64)
            card = build_bullion_card(mat, labels, rank=rank, source="comfyui_byo_offline")
            return io.NodeOutput(json.dumps(card, indent=2), float(card["rel_l2"]))

    class PlatonicAtlasEarsVADAndAlign(io.ComfyNode):
        @classmethod
        def define_schema(cls) -> io.Schema:
            return io.Schema(
                node_id="PlatonicAtlasEarsVADAndAlign",
                display_name="Platonic Stage 3: Atlas Ears 0-ML VAD + 4-Atom Aligner",
                category="Platonic/3_Whisper_AtlasEars",
                description="Runs deterministic 0-ML 300-3400Hz speech VAD + 4-Atom Vocal-Physics Viterbi DP Forced Aligner on ComfyUI AUDIO.",
                inputs=[
                    io.Audio.Input("audio"),
                    io.Int.Input("k_splits", default=4, min=1, max=32),
                ],
                outputs=[
                    io.Boolean.Output(display_name="speech_detected"),
                    io.String.Output(display_name="alignment_json"),
                ],
            )

        @classmethod
        def execute(cls, audio: dict[str, Any], k_splits: int) -> io.NodeOutput:
            _ensure_local_atomic_paths()
            from atlas_ears import align_4atom_viterbi_dp, extract_4_atoms, simple_speech_vad

            wf = audio["waveform"]
            sr = int(audio["sample_rate"])
            x = wf.detach().cpu().numpy() if hasattr(wf, "detach") else np.asarray(wf)
            mono = x.reshape(-1).astype(np.float32)
            speech = bool(simple_speech_vad(mono, sr=sr))
            atoms = extract_4_atoms(mono, sr=sr)
            bounds = align_4atom_viterbi_dp(atoms, k_splits=min(k_splits, max(1, len(atoms["rms"]) // 10)))
            return io.NodeOutput(speech, json.dumps({"speech_detected": speech, "sample_rate": sr, "boundary_frames_10ms": bounds}))

    class PlatonicTTSLedgerAndMaster(io.ComfyNode):
        @classmethod
        def define_schema(cls) -> io.Schema:
            return io.Schema(
                node_id="PlatonicTTSLedgerAndMaster",
                display_name="Platonic Stage 4: TTS Pronunciation Ledger & -3.5 dBTP Master",
                category="Platonic/4_Platonic_TTS",
                description="Applies deterministic PronunciationLedger + safe sentence chunking and -3.5 dBTP zero-clip mastering to AUDIO.",
                inputs=[
                    io.String.Input("text", multiline=True, default="The Seikilos epitaph and Kishotenketsu."),
                    io.String.Input("ledger_rules", multiline=True, default="Seikilos => say-kee-loss\nKishotenketsu => kee-sho-ten-ket-soo"),
                    io.Audio.Input("audio", optional=True),
                ],
                outputs=[
                    io.String.Output(display_name="chunks_json"),
                    io.String.Output(display_name="ledger_sha256"),
                    io.Audio.Output(display_name="mastered_audio"),
                ],
            )

        @classmethod
        def execute(cls, text: str, ledger_rules: str, audio: dict[str, Any] | None = None) -> io.NodeOutput:
            _ensure_local_atomic_paths()
            import torch
            from platonic_tts import PronunciationLedger, chunk_text_for_kokoro, master_audio_dbtp

            led = PronunciationLedger.parse(ledger_rules)
            chunks = chunk_text_for_kokoro(led.apply(text), max_chars=240)
            if audio is not None:
                wf = audio["waveform"]
                sr = int(audio["sample_rate"])
                arr = wf.detach().cpu().numpy() if hasattr(wf, "detach") else np.asarray(wf)
                mast = torch.from_numpy(master_audio_dbtp(arr, sr=sr))
                out_audio = {"waveform": mast, "sample_rate": sr}
            else:
                out_audio = {"waveform": torch.zeros((1, 1, 2400), dtype=torch.float32), "sample_rate": 24000}
            return io.NodeOutput(json.dumps(chunks, indent=2), led.digest(), out_audio)

    class PlatonicMusicVAERoundtrip(io.ComfyNode):
        @classmethod
        def define_schema(cls) -> io.Schema:
            return io.Schema(
                node_id="PlatonicMusicVAERoundtrip",
                display_name="Platonic Stage 5: Music Audio-VAE + Scalar RMS/-3.5 dBTP Master",
                category="Platonic/5_Music_VAE",
                description="ComfyUI 0.45.0 AUDIO <-> LATENT{'samples'} <-> AUDIO 128-bin HTK-Mel spectral round-trip with scalar RMS compressor and -3.5 dBTP tanh soft limiter.",
                inputs=[io.Audio.Input("audio")],
                outputs=[
                    io.Latent.Output(display_name="audio_latent"),
                    io.Audio.Output(display_name="audio_out"),
                ],
            )

        @classmethod
        def execute(cls, audio: dict[str, Any]) -> io.NodeOutput:
            _ensure_local_atomic_paths()
            import torch
            from platonic_music_vae import decode_audio_latent, encode_audio_latent

            wf = audio["waveform"]
            sr = int(audio["sample_rate"])
            arr = wf.detach().cpu().numpy() if hasattr(wf, "detach") else np.asarray(wf)
            lat = encode_audio_latent(arr, sr=sr)
            dec = decode_audio_latent(lat)
            lat_out = {"samples": torch.from_numpy(lat["samples"])}
            aud_out = {"waveform": torch.from_numpy(dec["waveform"]), "sample_rate": dec["sample_rate"]}
            return io.NodeOutput(lat_out, aud_out)


    class PlatonicNogoodFleaRadioTuner(io.ComfyNode):
        @classmethod
        def define_schema(cls) -> io.Schema:
            return io.Schema(
                node_id="PlatonicNogoodFleaRadioTuner",
                display_name="Platonic Stage 2B: Nogood-Flea Radio Tuner & Monkey-Ball Ratchet",
                category="Platonic/2_TE_VAE_Priors",
                description="Synthesizes <1 KB INT4 sparse-pruning Nogood Fleas + Lowdin NRAM + 4-State Monkey-Ball Ratchet (neither/greedy/nogood/both) with FM Radio-Tuner knee presets.",
                inputs=[
                    io.Combo.Input("monkey_ball_mode", options=["00_neither", "10_greedy_flea", "01_nogood_flea", "11_both_ratchet"], default="11_both_ratchet"),
                    io.Combo.Input("radio_station", options=["00_fm88_gentle", "01_fm95_balanced_knee", "10_fm101_surgical_lock", "11_fm107_full_fp32_ref"], default="10_fm101_surgical_lock"),
                    io.Float.Input("fine_tune_dial", default=1.0, min=0.0, max=1.0, step=0.05),
                    io.Combo.Input("size_quant_tier", options=["nano_weyl_a2_3bpw", "small_balanced_awq_int4", "base_fp8_e4m3", "base_bf16_mixed"], default="small_balanced_awq_int4"),
                    io.String.Input("positive_vectors_json", multiline=True, default="[[1,0,0,0,0,0,0,0],[0,1,0,0,0,0,0,0]]"),
                    io.String.Input("nogood_vectors_json", multiline=True, default="[[0.5,0,1,0,0,0,0,0],[0,0.5,0,1,0,0,0,0]]"),
                ],
                outputs=[
                    io.String.Output(display_name="pruned_vectors_json"),
                    io.String.Output(display_name="tuner_receipt_json"),
                ],
            )

        @classmethod
        def execute(cls, monkey_ball_mode: str, radio_station: str, fine_tune_dial: float, size_quant_tier: str, positive_vectors_json: str, nogood_vectors_json: str) -> io.NodeOutput:
            _ensure_local_atomic_paths()
            from platonic_dit_vit_laces import RADIO_PRESETS, build_nogood_flea_int4, monkey_ball_ratchet_step

            pos = np.array(json.loads(positive_vectors_json), dtype=np.float64)
            neg = np.array(json.loads(nogood_vectors_json), dtype=np.float64)
            preset = RADIO_PRESETS[radio_station]
            flea = build_nogood_flea_int4(pos, neg, rank=min(int(preset["rank"]), neg.shape[0]))
            alpha = float(preset["alpha"]) * float(fine_tune_dial)
            mixed = 0.8 * pos + 0.5 * neg[: len(pos)]
            out = monkey_ball_ratchet_step(mixed, mode=monkey_ball_mode, u_nogood=flea["basis"], alpha=alpha)
            rec = {
                "monkey_ball_mode": monkey_ball_mode,
                "radio_station": radio_station,
                "alpha_effective": round(alpha, 4),
                "size_quant_tier": size_quant_tier,
                "flea_packed_bytes": flea["packed_bytes"],
                "flea_sha256": flea["sha256"][:16],
            }
            return io.NodeOutput(json.dumps(out.round(5).tolist()), json.dumps(rec, indent=2))

    class PlatonicBroadcastDDBPopBuffer(io.ComfyNode):
        @classmethod
        def define_schema(cls) -> io.Schema:
            return io.Schema(
                node_id="PlatonicBroadcastDDBPopBuffer",
                display_name="Platonic Stage 2C: Broadcast DDB Op-Code Pop Buffer (M83)",
                category="Platonic/2_TE_VAE_Priors",
                description="4-Lane Fractionalized Subspace DDB + 0-ULP VL n-gram Op-Code Pop + M83 Schmitt Knee Polarity Flip inside a causal broadcast playout buffer.",
                inputs=[
                    io.Int.Input("subspace_rank", default=8, min=2, max=16),
                    io.Combo.Input("initial_polarity", options=["nogood", "greedy"], default="nogood"),
                    io.Int.Input("lookahead_frames", default=4, min=1, max=16),
                    io.String.Input("target_opcodes_json", default="[-2, 3, 1, -4, 0, 2, -1, 3]"),
                ],
                outputs=[
                    io.String.Output(display_name="popped_opcodes_json"),
                    io.String.Output(display_name="ddb_broadcast_receipt_json"),
                ],
            )

        @classmethod
        def execute(cls, subspace_rank: int, initial_polarity: str, lookahead_frames: int, target_opcodes_json: str) -> io.NodeOutput:
            _ensure_local_atomic_paths()
            from platonic_ddb_opcode_pop import (
                BroadcastDelayBuffer4Lane,
                FractionalizedSubspaceDDB,
                SchmittKneePolarityFlipper,
                VLNgramOpcodePopMembrane,
            )

            sec_raw = [int(x) for x in json.loads(target_opcodes_json)][:subspace_rank]
            while len(sec_raw) < subspace_rank:
                sec_raw.append(0)
            mem = VLNgramOpcodePopMembrane(tuple(sec_raw))
            ddb = FractionalizedSubspaceDDB(rank=subspace_rank)
            flipper = SchmittKneePolarityFlipper(initial_polarity=initial_polarity)
            cur = [0] * subspace_rank
            for step in range(subspace_rank * 10):
                ddb.verify_candidate_clean(cur)
                pop, culprit = mem.probe_1bit(tuple(cur))
                flipper.step(step, step / max(subspace_rank * 10, 1), popped_1bit=pop)
                if pop:
                    break
                cur = ddb.dynamic_backjump_step(cur, culprit)
            buf = BroadcastDelayBuffer4Lane(lookahead_frames=lookahead_frames, pop_detector=lambda x: x < 0, repair_fn=abs)
            emitted = [e for v in cur if (e := buf.push(v)) is not None] + buf.flush()
            rec = {
                "subspace_rank": subspace_rank,
                "queries_to_pop": mem.queries,
                "ddb_revisits": ddb.revisit_violations,
                "final_polarity": flipper.polarity,
                "schmitt_flips": len(flipper.flips),
                "buffer_pops_repaired": buf.pops_caught_before_emit,
                "buffer_emitted_len": len(emitted),
            }
            return io.NodeOutput(json.dumps(cur), json.dumps(rec, indent=2))

    class PlatonicNodesExtension(ComfyExtension):
        async def get_node_list(self) -> list[type[io.ComfyNode]]:
            return [
                PlatonicTokenizerEncode,
                PlatonicFlatProjectionGate,
                PlatonicLoadBullionPrior,
                PlatonicBuildBullionPrior,
                PlatonicAtlasEarsVADAndAlign,
                PlatonicTTSLedgerAndMaster,
                PlatonicNogoodFleaRadioTuner,
                PlatonicBroadcastDDBPopBuffer,
                PlatonicMusicVAERoundtrip,
            ]

    return PlatonicNodesExtension
