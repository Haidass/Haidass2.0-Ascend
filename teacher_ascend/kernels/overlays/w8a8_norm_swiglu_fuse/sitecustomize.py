import importlib.abc
import importlib.machinery
import importlib.util
import os
from pathlib import Path
import runpy
import sys

runpy.run_path(str(Path(__file__).resolve().parents[1] / "sitecustomize.py"), run_name="_phase4b_base_sitecustomize")


class Phase4bOverlayLoader(importlib.abc.Loader):
    def __init__(self, original_spec):
        self.original_spec = original_spec

    def create_module(self, spec):
        return self.original_spec.loader.create_module(self.original_spec)

    def exec_module(self, module):
        self.original_spec.loader.exec_module(module)
        print(f"PHASE4B_NORM_SWIGLU_OVERLAY={self.original_spec.origin} PID={os.getpid()}", file=sys.stderr, flush=True)


class Phase4bOverlayFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != "vllm_ascend.compilation.passes.norm_quant_fusion_pass":
            return None
        overlay = os.environ.get("PHASE4B_NORM_QUANT_PASS")
        if not overlay:
            return None
        original = importlib.util.spec_from_file_location(fullname, overlay)
        spec = importlib.machinery.ModuleSpec(fullname, Phase4bOverlayLoader(original), origin=overlay)
        spec.submodule_search_locations = original.submodule_search_locations
        return spec


if os.environ.get("PHASE4B_NORM_QUANT_PASS"):
    sys.meta_path.insert(0, Phase4bOverlayFinder())
