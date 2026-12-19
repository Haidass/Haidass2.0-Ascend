import importlib.util
import os
from pathlib import Path
import sys


_EXTENSION = None


def extension():
    global _EXTENSION
    if _EXTENSION is None:
        override = os.environ.get("GDN_EXTENSION_PATH")
        if override:
            artifacts = [Path(override)]
        else:
            here = Path(__file__).resolve()
            repo_root = here.parents[2]
            candidates = (
                repo_root,
                here.parent,
                repo_root / "csrc" / "teacher_gdn",
            )
            artifacts = []
            for directory in candidates:
                artifacts = sorted(directory.glob("gdn_decode_prepare_ext*.so"))
                if artifacts:
                    break
        if not artifacts:
            raise RuntimeError(
                "gdn_decode_prepare_ext is not built; run scripts/build_teacher_gdn.sh"
            )
        spec = importlib.util.spec_from_file_location("gdn_decode_prepare_ext", artifacts[0])
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[spec.name] = module
        _EXTENSION = module
    return _EXTENSION


def gdn_decode_prepare(mixed_qkv, a, b, a_log, dt_bias):
    return extension().gdn_decode_prepare(mixed_qkv, a, b, a_log, dt_bias)


def gdn_decode_prepare_fp32(mixed_qkv, a, b, a_log, dt_bias):
    return extension().gdn_decode_prepare_fp32(mixed_qkv, a, b, a_log, dt_bias)
