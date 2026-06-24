#!/bin/bash
# ═══════════════════════════════════════════════════
# SVG Keyframe Pipeline — Server Setup Script
# Server: aiv-au  |  User: jiu
# ═══════════════════════════════════════════════════
set -e

USERNAME="jiu"
BASE_DIR="/mnt/8TB_1/${USERNAME}"
PROJECT_DIR="${BASE_DIR}/projects/svg_keyframe"
CACHE_DIR="${BASE_DIR}/hf_cache"
CONDA_ENV="svg_keyframe"

echo "══════════════════════════════════════"
echo " SVG Keyframe Pipeline Setup"
echo " User: ${USERNAME}"
echo " Project: ${PROJECT_DIR}"
echo " HF Cache: ${CACHE_DIR}"
echo "══════════════════════════════════════"

# ── 1. Safety: verify we're in the right base path ──
if [ ! -d "${BASE_DIR}" ]; then
    echo "[ERROR] Base directory ${BASE_DIR} does not exist."
    echo "        Please run: mkdir -p ${BASE_DIR}"
    exit 1
fi

# ── 2. Set HF cache environment variables ──
export HF_HOME="${CACHE_DIR}"
export TRANSFORMERS_CACHE="${CACHE_DIR}"
export HF_DATASETS_CACHE="${CACHE_DIR}"

echo "[1/5] HF cache env vars set to ${CACHE_DIR}"

# Add to .bashrc if not already present
if ! grep -q "HF_HOME=${CACHE_DIR}" ~/.bashrc 2>/dev/null; then
    echo "" >> ~/.bashrc
    echo "# SVG Keyframe Pipeline — HF cache (DO NOT USE shared cache)" >> ~/.bashrc
    echo "export HF_HOME=${CACHE_DIR}" >> ~/.bashrc
    echo "export TRANSFORMERS_CACHE=${CACHE_DIR}" >> ~/.bashrc
    echo "export HF_DATASETS_CACHE=${CACHE_DIR}" >> ~/.bashrc
    echo "  Added HF env vars to ~/.bashrc"
fi

# ── 3. Create directories ──
mkdir -p "${PROJECT_DIR}"
mkdir -p "${CACHE_DIR}"
echo "[2/5] Directories created"

# ── 4. Conda environment ──
echo "[3/5] Setting up conda environment: ${CONDA_ENV}"

# Check if conda env exists
if conda info --envs | grep -q "${CONDA_ENV}"; then
    echo "  Conda env '${CONDA_ENV}' already exists. Activating..."
else
    echo "  Creating conda env '${CONDA_ENV}' (python=3.10)..."
    conda create -n "${CONDA_ENV}" python=3.10 -y
fi

# Activate
eval "$(conda shell.bash hook)"
conda activate "${CONDA_ENV}"
echo "  Active python: $(which python)"
echo "  Python version: $(python --version)"

# ── 5. Install PyTorch (CUDA 11.8) ──
echo "[4/5] Installing PyTorch with CUDA 11.8..."
pip install -U pip
pip install torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu118

# ── 6. Install pipeline dependencies ──
echo "[5/5] Installing pipeline dependencies..."
pip install -r "${PROJECT_DIR}/requirements.txt"

# ── Verify ──
echo ""
echo "══════════════════════════════════════"
echo " Verification"
echo "══════════════════════════════════════"
python -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'GPU count: {torch.cuda.device_count()}')
    print(f'CUDA version: {torch.version.cuda}')
"

python -c "
import transformers, lxml, cairosvg
print(f'transformers: {transformers.__version__}')
print('lxml: OK')
print('cairosvg: OK')
"

echo ""
echo "══════════════════════════════════════"
echo " Setup complete!"
echo ""
echo " To run:"
echo "   conda activate ${CONDA_ENV}"
echo "   cd ${PROJECT_DIR}"
echo "   python scripts/run_case.py --model qwen --case B1"
echo "   python scripts/run_case.py --model qwen --all_cases"
echo "══════════════════════════════════════"
