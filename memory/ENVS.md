# Environment Setup

Prepare an accelerator environment for the pinned `vllm/` submodule, then use
the repository build helper. The CUDA workflow uses Python 3.12 and CUDA 12.8;
the ROCm workflow uses the matching ROCm/PyTorch toolchain.

## CUDA / NVIDIA

The host needs a working NVIDIA driver and, for Docker, Docker plus NVIDIA
Container Toolkit. The build environment needs Python 3.12, CUDA 12.8 with
`nvcc`, a C/C++ compiler, Git, Ninja, CMake, and `uv`.

A container can mount the repository at `/workspace`:

```bash
docker run --gpus all -it --shm-size=128g \
  -v <repo-dir>:/workspace \
  --name <container-name> ubuntu:22.04 bash
```

Install the dependencies above inside the container before building. From the
repository root:

```bash
uv pip install cmake setuptools_scm immutabledict langdetect matplotlib --system
git submodule update --init --recursive
scripts/vllm_incremental_build.sh setup --confirm-setup-or-configure
scripts/vllm_incremental_build.sh configure --confirm-setup-or-configure
scripts/vllm_incremental_build.sh build
```

The helper defaults to `TORCH_BACKEND=cu128` and `UV_SYSTEM_PYTHON=1`.
It installs the Python editable package, configures the CMake release tree,
and builds native components. Set `PYTHON` to select another interpreter.

The fused HEAL CUDA operators need CUTLASS 3.9.2 headers:

```bash
HEAL_CUTLASS_DIR=/path/to/cutlass-3.9.2 \
  scripts/vllm_incremental_build.sh build
```

`HEAL_CUDA_ARCH=80` selects A100 and `HEAL_CUDA_ARCH=90` selects H100;
otherwise the extension detects the visible GPU. See `scripts/README.md` for
incremental builds and fused operators.

## ROCm / AMD

The host needs the ROCm driver stack, accessible `/dev/kfd` and `/dev/dri`,
and membership in the `video` and `render` groups. The vLLM ROCm image
provides Python, PyTorch, and ROCm runtime components:

```bash
docker run -it --device=/dev/kfd --device=/dev/dri \
  --group-add=video --group-add=render --shm-size=128g \
  -v <repo-dir>:/workspace --name <container-name> \
  --entrypoint /bin/bash vllm/vllm-openai-rocm:v0.19.0
```

The container also needs a C/C++ compiler, Git, Ninja, CMake, and `uv`.
Use the mounted source checkout in place of the image's preinstalled wheel:

```bash
pip uninstall -y vllm
uv pip install cmake setuptools_scm immutabledict langdetect matplotlib --system
cd /workspace
git submodule update --init --recursive
cd vllm
uv pip install -v -e . --no-build-isolation --system
PYTORCH_ROCM_ARCH=gfx942 cmake -G Ninja -S . -B cmake-build-release \
  -DVLLM_TARGET_DEVICE=rocm \
  -DVLLM_PYTHON_EXECUTABLE="$(which python)" \
  -DROCM_PATH=/opt/rocm -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$(pwd)"
PYTORCH_ROCM_ARCH=gfx942 cmake --build cmake-build-release --target install -j 32
```

Set `PYTORCH_ROCM_ARCH` for the target GPU; `gfx942` is the MI300 example.
ROCm uses hipBLASLt for the fused HEAL operators.

## Experiment Patch Selection

Each experiment uses one standalone patch from `patches/` against the clean
pinned vLLM base. CUDA runners use `prepare-version` to apply and build:

```bash
scripts/vllm_incremental_build.sh prepare-version VLLM_HEAL
# Run the experiment.
scripts/vllm_incremental_build.sh revert-version
```

For ROCm, use `apply-version`, rebuild the ROCm CMake install target above,
run the experiment, and use `revert-version`. Final paper commands and
configuration choices are in `tests/README.md`.
