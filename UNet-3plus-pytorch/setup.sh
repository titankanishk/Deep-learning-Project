#!/usr/bin/env bash
# =============================================================================
# setup.sh – Install dependencies for UNet3Plus + DeepGlobe Road Extraction
# =============================================================================
# Run this ONCE before training:
#   cd UNet-3plus-pytorch
#   bash setup.sh
# =============================================================================

set -e

echo "============================================"
echo "  UNet3Plus DeepGlobe – Environment Setup"
echo "============================================"

# Detect CUDA version to pick the right PyTorch wheel
CUDA_VER=$(nvcc --version 2>/dev/null | grep -oP 'release \K[\d.]+' | head -1)

if [ -z "$CUDA_VER" ]; then
    echo "No CUDA detected – installing CPU-only PyTorch"
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
elif [[ "$CUDA_VER" == 12* ]]; then
    echo "CUDA $CUDA_VER detected – installing PyTorch for CUDA 12.1"
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
elif [[ "$CUDA_VER" == 11* ]]; then
    echo "CUDA $CUDA_VER detected – installing PyTorch for CUDA 11.8"
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
else
    echo "CUDA $CUDA_VER – falling back to CPU PyTorch"
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
fi

# Other requirements
pip install yacs tqdm Pillow numpy tensorboard

echo ""
echo "✓ All packages installed."
echo ""
echo "Next steps:"
echo "  cd UNet-3plus-pytorch"
echo "  python train_deepglobe.py --cfg config/deepglobe.yaml --data_dir ../deep_globe"
