import asyncio
import importlib.util
import json
import math
import os
import pathlib
import sys
import tempfile
import unittest

import numpy as np
import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _resolve_comfy_root() -> pathlib.Path:
    env_root = os.environ.get("COMFYUI_ROOT")
    if env_root:
        return pathlib.Path(env_root).expanduser().resolve()
    for cand in (REPO_ROOT.parent / "ComfyUI", REPO_ROOT.parents[1]):
        if (cand / "comfy_api").is_dir():
            return cand.resolve()
    return (REPO_ROOT.parent / "ComfyUI").resolve()


def load_pkg_as_module():
    comfy_root = _resolve_comfy_root()
    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))
    if str(REPO_ROOT.parent) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT.parent))
    spec = importlib.util.spec_from_file_location(
        "comfyui_platonic_nodes",
        str(REPO_ROOT / "__init__.py"),
        submodule_search_locations=[str(REPO_ROOT)],
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["comfyui_platonic_nodes"] = mod
    spec.loader.exec_module(mod)
    return mod


class TestComfyUIPlatonicNodesV3(unittest.TestCase):
    def test_security_and_no_v1_globals(self):
        for py in REPO_ROOT.glob("*.py"):
            txt = py.read_text(encoding="utf-8")
            self.assertNotIn("NODE_CLASS_MAPPINGS", txt)
            self.assertNotIn("allow_pickle=True", txt)
            self.assertNotIn("shell=True", txt)
            self.assertNotIn("os.system(", txt)
            self.assertNotIn("eval(", txt)
            self.assertNotIn("exec(", txt)

    def test_live_comfyui_045_v3_entrypoint_and_all_9_nodes(self):
        mod = load_pkg_as_module()
        ext = asyncio.run(mod.comfy_entrypoint())
        nodes = asyncio.run(ext.get_node_list())
        self.assertEqual(len(nodes), 9)
        by_id = {}
        for cls in nodes:
            sc = cls.define_schema()
            self.assertIsInstance(sc.inputs, list)
            self.assertIsInstance(sc.outputs, list)
            by_id[sc.node_id] = cls

        # Stage 1: Tokenizer
        out1 = by_id["PlatonicTokenizerEncode"].execute("Platonic Nodes 2026: Εν αρχη!")
        diag1 = json.loads(out1[1])
        self.assertTrue(diag1["lossless_exact"])

        # Stage 2: Build-Your-Own Bullion + FlatProjectionGate (both exact orthogonal tie-stability and 12x4 collapse/pass)
        out2_byo = by_id["PlatonicBuildBullionPrior"].execute('{"a":[1,0,0,0],"b":[0,1,0,0],"c":[0,0,1,0],"d":[0,0,0,1]}', 2)
        self.assertIn("platonic.bullion.card/v1", out2_byo[0])
        out2_gate_orth = by_id["PlatonicFlatProjectionGate"].execute("[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1],[1,1,0,0],[0,0,1,1]]", 4)
        self.assertEqual(out2_gate_orth[0], "PASS_ROUNDTRIP")
        m12 = "[[-1.2609,0.0768,-0.3174,-1.1588],[-0.3193,-0.8909,-1.7225,0.0549],[-0.6428,0.0046,-0.2283,0.2044],[-0.253,-2.1684,1.3934,-0.7995],[1.345,-0.135,-1.6242,1.1701],[-1.4499,-0.2864,-1.0105,0.4091],[0.1868,0.1634,-0.1568,0.1836],[-1.2654,-1.6711,0.1553,-1.7044],[-0.8766,0.4221,1.2259,1.5664],[0.6891,0.0412,0.6384,1.1805],[0.1984,-0.4284,-0.3631,-0.3721],[1.7643,-0.6229,2.0131,-1.3766]]"
        out2_gate_pass = by_id["PlatonicFlatProjectionGate"].execute(m12, 4)
        out2_gate_fail = by_id["PlatonicFlatProjectionGate"].execute(m12, 1)
        self.assertEqual(out2_gate_pass[0], "PASS_ROUNDTRIP")
        self.assertEqual(out2_gate_fail[0], "REJECT_PROJECTION_ARTIFACT")

        # Stage 3 & 4 & 5: Closed audio contract
        sr = 16000
        t = np.linspace(0.0, 1.5, int(1.5 * sr), endpoint=False)
        syll = 0.5 * (1.0 + np.sin(2.0 * math.pi * 4.0 * t))
        f0 = 150.0 + 35.0 * np.sin(2.0 * math.pi * 1.1 * t); ph = np.cumsum(2.0 * math.pi * f0 / sr); sig = ((np.maximum(0.0, np.sin(2.0 * math.pi * 3.5 * t)) ** 2) * sum((1.0 / k) * np.sin(k * ph) for k in range(3, 18))); sig = (0.35 * sig / np.max(np.abs(sig))).astype(np.float32)
        audio_in = {"waveform": torch.from_numpy(sig[None, None, :]), "sample_rate": sr}

        out4 = by_id["PlatonicTTSLedgerAndMaster"].execute("Seikilos!", "Seikilos => say-kee-loss", audio_in)
        self.assertIn("say-kee-loss", out4[0])
        self.assertEqual(int((out4[2]["waveform"].abs() >= 0.995).sum().item()), 0)

        out3 = by_id["PlatonicAtlasEarsVADAndAlign"].execute(out4[2], 3)
        self.assertTrue(out3[0])

        out2b = by_id["PlatonicNogoodFleaRadioTuner"].execute("11_both_ratchet", "10_fm101_surgical_lock", 1.0, "small_balanced_awq_int4", "[[1,0,0,0,0,0,0,0],[0,1,0,0,0,0,0,0]]", "[[0.5,0,1,0,0,0,0,0],[0,0.5,0,1,0,0,0,0]]")
        self.assertIn("10_fm101_surgical_lock", out2b[1])
        out2c = by_id["PlatonicBroadcastDDBPopBuffer"].execute(8, "nogood", 4, "[-2, 3, 1, -4, 0, 2, -1, 3]")
        rec2c = json.loads(out2c[1])
        self.assertEqual(rec2c["ddb_revisits"], 0)
        self.assertEqual(rec2c["final_polarity"], "greedy")
        out5 = by_id["PlatonicMusicVAERoundtrip"].execute(audio_in)
        self.assertIn("samples", out5[0])
        self.assertEqual(int((out5[1]["waveform"].abs() >= 0.995).sum().item()), 0)

    def test_offline_and_tamper_fail_closed(self):
        mod = load_pkg_as_module()
        from comfyui_platonic_nodes.registry import resolve_pinned_artifact

        with tempfile.TemporaryDirectory() as td:
            old_off = os.environ.get("HF_HUB_OFFLINE")
            os.environ["HF_HUB_OFFLINE"] = "1"
            try:
                with self.assertRaises(RuntimeError):
                    resolve_pinned_artifact("Atlas3D/platonic-priors-starter", "gutenberg27_r16.bullion", auto_download=True, models_root=pathlib.Path(td))
                # Write a tampered file -> must fail SHA-256 check!
                p = pathlib.Path(td) / "platonic_priors" / "gutenberg27_r16.bullion"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text('{"tampered": true}')
                with self.assertRaises(ValueError):
                    resolve_pinned_artifact("Atlas3D/platonic-priors-starter", "gutenberg27_r16.bullion", auto_download=False, models_root=pathlib.Path(td))
            finally:
                if old_off is None:
                    os.environ.pop("HF_HUB_OFFLINE", None)
                else:
                    os.environ["HF_HUB_OFFLINE"] = old_off


if __name__ == "__main__":
    unittest.main()
