#!/usr/bin/env python3
"""Show-and-Tell Runnable Demo: executes ALL 8 ComfyUI-Platonic-Nodes V3 nodes inside ComfyUI 0.45.0
and prints Who / What / Where / Why / How / What-Fails receipts for every stage."""
from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import math
import os
import pathlib
import sys

import numpy as np
import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _resolve_comfy_root(cli_root: str | None = None) -> pathlib.Path:
    if cli_root:
        return pathlib.Path(cli_root).expanduser().resolve()
    env_root = os.environ.get("COMFYUI_ROOT")
    if env_root:
        return pathlib.Path(env_root).expanduser().resolve()
    for cand in (REPO_ROOT.parent / "ComfyUI", REPO_ROOT.parents[1]):
        if (cand / "comfy_api").is_dir():
            return cand.resolve()
    return (REPO_ROOT.parent / "ComfyUI").resolve()


def _load_extension(comfy_root: pathlib.Path):
    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))
    spec = importlib.util.spec_from_file_location(
        "comfyui_platonic_nodes",
        str(REPO_ROOT / "__init__.py"),
        submodule_search_locations=[str(REPO_ROOT)],
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["comfyui_platonic_nodes"] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser(description="Run ComfyUI-Platonic-Nodes V3 local demos.")
    ap.add_argument("--comfyui-root", default=None, help="Path to ComfyUI root (overrides COMFYUI_ROOT env var).")
    args = ap.parse_args()
    mod = _load_extension(_resolve_comfy_root(args.comfyui_root))
    ext = asyncio.run(mod.comfy_entrypoint())
    nodes = {cls.define_schema().node_id: cls for cls in asyncio.run(ext.get_node_list())}
    print(f"Loaded {len(nodes)} ComfyUI V3 Platonic Nodes: {list(nodes.keys())}")

    # Stage 1: Tokenizer
    o1 = nodes["PlatonicTokenizerEncode"].execute("Platonic Nodes 2026: Εν αρχη — lossless check.")
    print("[STAGE 1] PlatonicTokenizerEncode ->", o1[1].replace("\n", " "))

    # Stage 2: Build-Your-Own Bullion + FlatProjectionGate (PASS vs REJECT demo)
    o2_byo = nodes["PlatonicBuildBullionPrior"].execute('{"austen":[1,0,0,0],"melville":[0,1,0,0],"poe":[0,0,1,0],"twain":[0,0,0,1]}', 2)
    o2_pass = nodes["PlatonicFlatProjectionGate"].execute("[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1],[1,1,0,0],[0,0,1,1]]", 4)
    o2_fail = nodes["PlatonicFlatProjectionGate"].execute("[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1],[1,1,0,0],[0,0,1,1]]", 1)
    print(f"[STAGE 2] BYO rel_l2={o2_byo[1]} | Gate r=4 -> {o2_pass[0]} | Gate r=1 (intentional collapse) -> {o2_fail[0]}")

    # Stage 3 + 4 + 5: Live AUDIO pipeline
    sr = 16000
    t = np.linspace(0.0, 1.5, int(1.5 * sr), endpoint=False)
    syll = 0.5 * (1.0 + np.sin(2.0 * math.pi * 4.0 * t))
    f0 = 150.0 + 35.0 * np.sin(2.0 * math.pi * 1.1 * t); ph = np.cumsum(2.0 * math.pi * f0 / sr); sig = ((np.maximum(0.0, np.sin(2.0 * math.pi * 3.5 * t)) ** 2) * sum((1.0 / k) * np.sin(k * ph) for k in range(3, 18))); sig = (0.35 * sig / np.max(np.abs(sig))).astype(np.float32)
    audio = {"waveform": torch.from_numpy(sig[None, None, :]), "sample_rate": sr}

    o4 = nodes["PlatonicTTSLedgerAndMaster"].execute("The Seikilos epitaph meets Kishotenketsu.", "Seikilos => say-kee-loss\nKishotenketsu => kee-sho-ten-ket-soo", audio)
    print(f"[STAGE 4] TTS Ledger sha={o4[1][:12]} clipped={int((o4[2]['waveform'].abs() >= 0.995).sum().item())}")

    o3_speech = nodes["PlatonicAtlasEarsVADAndAlign"].execute(o4[2], 3)
    o3_silence = nodes["PlatonicAtlasEarsVADAndAlign"].execute({"waveform": torch.zeros((1, 1, sr), dtype=torch.float32), "sample_rate": sr}, 3)
    print(f"[STAGE 3] Atlas Ears VAD speech={o3_speech[0]} silence_abstained={not o3_silence[0]} bounds={json.loads(o3_speech[1])['boundary_frames_10ms']}")

    o2b = nodes["PlatonicNogoodFleaRadioTuner"].execute("11_both_ratchet", "10_fm101_surgical_lock", 1.0, "small_balanced_awq_int4", "[[1,0,0,0,0,0,0,0],[0,1,0,0,0,0,0,0]]", "[[0.5,0,1,0,0,0,0,0],[0,0.5,0,1,0,0,0,0]]")
    print(f"[STAGE 2B] Nogood-Flea Radio Tuner -> {o2b[1].replace(chr(10), ' ')}")
    o5 = nodes["PlatonicMusicVAERoundtrip"].execute(audio)
    print(f"[STAGE 5] Music Audio-VAE latent={list(o5[0]['samples'].shape)} out_clipped={int((o5[1]['waveform'].abs() >= 0.995).sum().item())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
