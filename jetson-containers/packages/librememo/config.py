"""dusty-nv/jetson-containers package definition for LibreMemo V2 contributor nodes.

Supports both Jetson Orin (64 GB Ampere SM_87) and Jetson Thor using upstream
prebuilt `vllm` (default, FP4 Marlin @ 131k ctx) or `llama_cpp` (GGUF Q4_K_M) layers.
"""


def _make_variant(name: str, backend: str, dep: str, default: bool = False):
    pkg = package.copy()  # noqa: F821 — injected by jetson-containers loader
    pkg["name"] = name
    pkg["depends"] = [dep]
    pkg["build_args"] = {
        "LIBREMEMO_BACKEND": backend,
    }
    if default:
        pkg["alias"] = "librememo"
    return pkg


package = [
    _make_variant("librememo:vllm", backend="vllm", dep="vllm", default=True),
    _make_variant("librememo:llamacpp", backend="llamacpp", dep="llama_cpp", default=False),
]
