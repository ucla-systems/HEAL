# Build and Patch Helpers

`vllm_incremental_build.sh` manages standalone patches and the CMake
incremental build. Prepare the accelerator environment with `memory/ENVS.md`.

## Initial Setup and Incremental Builds

From the repository root:

```bash
scripts/vllm_incremental_build.sh setup --confirm-setup-or-configure
scripts/vllm_incremental_build.sh configure --confirm-setup-or-configure
scripts/vllm_incremental_build.sh build
```

`setup` installs build dependencies and the Python editable package from source.
`configure` generates the release CMake tree, and `build` compiles the native
components. Later native-code changes need only `build`.

Build artifacts stay in `vllm/cmake-build-release/`; the install target copies
rebuilt shared libraries into the editable package. Optional settings include
`JOBS=32`, `TARGET=install`, `PRESET=release`, `PYTHON`, and `VLLM_DIR`.

When the applied HEAL patch provides `csrc/heal_fused/setup.py`, `build`
also compiles the split/pair GEMM and normalization operators into
`vllm/_heal_fused_C.so` for the final HEAL serving profile.

CUDA builds need CUTLASS 3.9.2 headers:

```bash
HEAL_CUTLASS_DIR=/path/to/cutlass-3.9.2 \
  PYTHON=/path/to/venv/bin/python scripts/vllm_incremental_build.sh build
```

`HEAL_CUDA_ARCH=80` selects A100 and `HEAL_CUDA_ARCH=90` selects H100;
otherwise the extension detects the visible GPU. ROCm uses hipBLASLt; its CMake
build commands are in `memory/ENVS.md`.

## Experiment Patch Selection

Patches in `patches/` are standalone diffs from the pinned vLLM submodule
commit. Apply one patch, build, run the experiment, then revert:

```bash
scripts/vllm_incremental_build.sh prepare-version VLLM_ORIGINAL
# Run the experiment.
scripts/vllm_incremental_build.sh revert-version
```

`prepare-version` applies the selected patch to a clean vLLM tree and runs
the incremental build. `apply-version` stops after patch application.
`list-versions` lists the patch names and `status` shows the current selection.
`save-version VERSION` saves implementation changes as `patches/VERSION.patch`.

Experiment artifacts belong under `output/`, `figures/`, `tables/`, or the
runner's output directories. Keep `scripts/` limited to source.
