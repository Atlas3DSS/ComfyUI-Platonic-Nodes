from __future__ import annotations
from .registry import register_folder_paths


async def comfy_entrypoint():
    register_folder_paths()
    from .nodes_v3 import build_extension_classes

    ext_cls = build_extension_classes()
    return ext_cls()
