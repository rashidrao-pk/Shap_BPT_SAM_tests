#!/usr/bin/env bash
# Faster PyTorch for the A100 nodes. EPITO's own build (/opt/pytorch-v2.7.1) has no cuDNN, NVIDIA's library for fast
# convolutions, so YOLO and other CNNs run far below the A100's speed.
#
# Run on an epito GPU node, from the repository root:
#   bash src/hpc/setup_epito_cudnn.sh
#
# Creates pt_312_sam_cudnn with only the official PyTorch inside. Every other package (Ultralytics, NumPy, OpenCV,
# SAM-2, shap_bpt ...) is read from pt_312_sam, which is not changed. Safe to rerun.
# Use it in batch jobs with: sbatch --export=ALL,SAM_ENV=/beegfs/home/mrashid/pt_312_sam_cudnn ...
set -euo pipefail
BASE_ENV=${BASE_ENV:-/beegfs/home/mrashid/pt_312_sam}
NEW_ENV=${NEW_ENV:-/beegfs/home/mrashid/pt_312_sam_cudnn}
# 2.10 is the first version with both A100 support and a CUDA torchvision for aarch64.
TORCH_VERSION=${TORCH_VERSION:-2.10.0}
TORCHVISION_VERSION=${TORCHVISION_VERSION:-0.25.0}
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}

[[ $(uname -m) == aarch64 ]] || { echo 'Run this on an epito node (aarch64).' >&2; exit 1; }
nvidia-smi -L || { echo 'No GPU here; run this inside a GPU session.' >&2; exit 1; }
deactivate 2>/dev/null || true
unset PYTHONPATH  # The interactive setup points it at /opt, which would hide the new PyTorch

BASE_SITE=$BASE_ENV/lib/python3.12/site-packages
NEW_SITE=$NEW_ENV/lib/python3.12/site-packages
[[ -d $BASE_SITE ]] || { echo "Missing $BASE_SITE" >&2; exit 1; }
[[ -x $NEW_ENV/bin/python ]] || python3.12 -m venv "$NEW_ENV"

# The same NumPy and Pillow as the base environment: newer ones would hide them and break the BPT extension.
version() { "$BASE_ENV/bin/python" -c "from importlib.metadata import version; print(version('$1'))"; }
"$NEW_ENV/bin/python" -m pip install "torch==$TORCH_VERSION+${TORCH_INDEX##*/}" \
  "torchvision==$TORCHVISION_VERSION+${TORCH_INDEX##*/}" "numpy==$(version numpy)" "pillow==$(version pillow)" \
  --index-url "$TORCH_INDEX" --extra-index-url https://pypi.org/simple

# Read the remaining packages from the base environment. Its .pth files are not followed (one adds /opt's PyTorch),
# so the editable installs are repeated here.
{
  echo "$BASE_SITE"
  for file in "$BASE_SITE"/__editable__.{shap_bpt,sam_2,sam3}-*.pth; do
    if [[ -f $file ]]; then cat "$file"; echo; fi
  done
} > "$NEW_SITE/zz_base_env.pth"

"$NEW_ENV/bin/python" - <<'PY'
import time
import cv2, numpy, torch, torchvision, ultralytics
from shap_bpt import bpt
from torchvision.ops import nms
print("torch", torch.__version__, torch.__file__)
print("torchvision", torchvision.__version__, "| numpy", numpy.__version__, "| opencv", cv2.__version__,
      "| ultralytics", ultralytics.__version__)
assert torch.cuda.is_available(), "PyTorch cannot use the GPU (see the warning above; the driver may be too old)"
print("GPU:", torch.cuda.get_device_name(0), "| compiled for", torch.cuda.get_arch_list())
assert torch.backends.cudnn.is_available(), "cuDNN is still missing"
print("cuDNN:", torch.backends.cudnn.version(), "| BPT extension:", bpt.__file__)
nms(torch.tensor([[0., 0., 9., 9.]], device="cuda"), torch.ones(1, device="cuda"), .5)
net = ultralytics.YOLO("src/checkpoints/yolo11s.pt").model.cuda().eval().fuse()
images = torch.rand(80, 3, 448, 640, device="cuda")
with torch.inference_mode():
    for _ in range(6):
        torch.cuda.synchronize(); start = time.time(); net(images); torch.cuda.synchronize()
        speed = len(images) / (time.time() - start)
print(f"YOLO11s: {speed:.0f} images/s (135 with /opt/pytorch-v2.7.1)")
PY
echo "Ready: $NEW_ENV"
