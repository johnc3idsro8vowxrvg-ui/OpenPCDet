# AGENTS.md

## Cursor Cloud specific instructions

### Project Overview

OpenPCDet is a PyTorch-based toolbox for LiDAR-based 3D object detection from point clouds. It is a single Python/CUDA package (`pcdet`), not a web application or microservice. There are no servers, databases, or docker-compose services.

### Environment Setup

- **CUDA toolkit 12.5** is installed at `/usr/local/cuda-12.5`. The following env vars must be set (already in `~/.bashrc`):
  - `PATH=/usr/local/cuda-12.5/bin:$PATH`
  - `LD_LIBRARY_PATH=/usr/local/cuda-12.5/lib64:$LD_LIBRARY_PATH`
  - `CUDA_HOME=/usr/local/cuda-12.5`
  - `TORCH_CUDA_ARCH_LIST="8.0+PTX"` (required because no physical GPU is present for auto-detection)
- **PyTorch** is installed with `cu124` (CUDA 12.4) support, which is compatible with the CUDA 12.5 toolkit for compilation.
- **spconv-cu124** is installed for sparse convolution support.
- The `pcdet` package is installed in development mode via `python3 setup.py develop --user`.

### Key Gotchas

1. **No physical GPU**: The Cloud VM has no NVIDIA GPU. CUDA extensions compile fine (nvcc is available), but **runtime GPU operations fail**. Model training, inference, and any code calling `.cuda()` will error. Use CPU-only testing where possible.
2. **`TORCH_CUDA_ARCH_LIST`**: Must be set before running `python3 setup.py develop`. Without it, PyTorch cannot detect GPU architecture and fails with `IndexError: list index out of range`.
3. **kornia version**: Must use `kornia==0.6.12`. Newer versions cause TorchScript JIT errors in `pcdet/datasets/argo2/argo2_utils/so3.py`.
4. **Config paths**: Config YAML files use relative paths (e.g., `_BASE_CONFIG_: cfgs/dataset_configs/kitti_dataset.yaml`). Run scripts from the `tools/` directory.
5. **python3-dev**: Required for building `SharedArray` C extension. Install with `apt-get install python3-dev`.

### Lint

No formal linting config exists. Run `flake8 pcdet/ --select=E9,F63,F7,F82` for critical errors. Pre-existing lint issues exist in the codebase.

### Testing

No unit test framework exists. The project's `tools/test.py` is a model evaluation script (requires GPU + dataset). Verify the dev environment by running:

```bash
cd /workspace/tools && python3 -c "
import pcdet; from pcdet.config import cfg, cfg_from_yaml_file;
from pcdet.models import build_network; from pcdet.datasets import KittiDataset;
from pcdet.ops.iou3d_nms import iou3d_nms_cuda;
print('pcdet', pcdet.__version__, '- all imports OK')
"
```

### Building

Rebuild CUDA extensions after code changes to `pcdet/ops/`:

```bash
cd /workspace && TORCH_CUDA_ARCH_LIST="8.0+PTX" python3 setup.py develop --user
```

### Running (requires GPU)

Training and inference scripts are in `tools/`. See `docs/GETTING_STARTED.md` for dataset preparation and model training commands. All require a physical NVIDIA GPU.
