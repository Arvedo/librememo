# NVIDIA Jetson Support (`dusty-nv/jetson-containers`)

LibreMemo's Jetson containers build directly on top of [**`dusty-nv/jetson-containers`**](https://github.com/dusty-nv/jetson-containers) (`dustynv/vllm` and `dustynv/llama_cpp`), eliminating JetPack/L4T CUDA/PyTorch/vLLM compilation boilerplate on **Jetson Orin (64 GB, SM_87)** and **Jetson Thor**.

## Option 1 — Quickstart with Prebuilt Base Images (Fastest)
```bash
# vLLM FP4 Marlin (recommended on Jetson Orin 64 GB / Thor — drains longctx @ 131k)
docker build -f docker/Dockerfile.jetson -t librememo-jetson .
docker run -d --restart unless-stopped --runtime nvidia \
  -e HF_TOKEN=hf_... -e CONTRIBUTOR_NAME="Your Name" \
  -v librememo_cache:/cache librememo-jetson

# llama.cpp GGUF Q4_K_M alternative (32 GB or 64 GB Jetson)
docker build -f docker/Dockerfile.jetson-llamacpp -t librememo-jetson-llamacpp .
docker run -d --restart unless-stopped --runtime nvidia \
  -e HF_TOKEN=hf_... -e CONTRIBUTOR_NAME="Your Name" -e PROFILE=jetson \
  -v librememo_cache:/cache librememo-jetson-llamacpp
```

## Option 2 — Build via `dusty-nv/jetson-containers` Package Spec
Drop `jetson-containers/packages/librememo/` into a `jetson-containers` checkout (or pass `--package-dirs`):
```bash
git clone https://github.com/dusty-nv/jetson-containers
cd jetson-containers
bash install.sh

# Build & auto-test on your exact JetPack / L4T version (Orin or Thor)
jetson-containers build --package-dirs /path/to/librememo/jetson-containers/packages librememo:vllm
# Or GGUF variant:
jetson-containers build --package-dirs /path/to/librememo/jetson-containers/packages librememo:llamacpp
```

## GitHub Actions Workflow Generation
Following [`dusty-nv/jetson-containers/.github/workflows/scripts/README.md`](https://github.com/dusty-nv/jetson-containers/blob/master/.github/workflows/scripts/README.md), this repository ships `.github/workflows/jetson-containers.yml` to validate our Jetson package config on every PR and build Orin / Thor ARM64 containers via `workflow_dispatch`.
