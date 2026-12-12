# NVIDIA Jetson Support (`dusty-nv/jetson-containers`)

If you want to run a LibreMemo V2 contributor node on Jetson Orin (64 GB, SM_87) or Jetson Thor, you do not need to compile JetPack, CUDA, or vLLM from scratch—these setups build directly on prebuilt `dustynv/vllm` or `dustynv/llama_cpp` base images. Thanks to everyone contributing Jetson hardware cycles to the experiment!

---

## Option 1 — Prebuilt Base Images

```bash
# vLLM FP4 Marlin (Jetson Orin 64 GB / Thor — drains longctx @ 131k)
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

You can also use `jetson-containers/packages/librememo/` directly inside a `jetson-containers` checkout:
```bash
git clone https://github.com/dusty-nv/jetson-containers
cd jetson-containers
bash install.sh

jetson-containers build --package-dirs /path/to/librememo/jetson-containers/packages librememo:vllm
# Or GGUF variant:
jetson-containers build --package-dirs /path/to/librememo/jetson-containers/packages librememo:llamacpp
```

## Workflow Validation

This repo includes `.github/workflows/jetson-containers.yml` (following [`dusty-nv/jetson-containers/.github/workflows/scripts/README.md`](https://github.com/dusty-nv/jetson-containers/blob/master/.github/workflows/scripts/README.md)) to validate the package spec on pull requests and build ARM64 containers manually via `workflow_dispatch`.
