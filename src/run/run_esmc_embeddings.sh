#!/bin/bash
#SBATCH --job-name=esmc300m_embed
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/esmc300m_embed_%j.out
#SBATCH --error=logs/esmc300m_embed_%j.err

# Navigate to the project root on the compute node
cd /home/projects/thesis_s204692_s204581/thesis2026

# Activate ESM-C venv (server uses venvs, not conda). On hub1 only
# env_esmc_server exists (it generated the 300m/600m HDF5s, esm 3.4.0);
# the env_esmc branch below is a legacy local-dev fallback only.
if [ -f "env_esmc_server/bin/activate" ]; then
    source env_esmc_server/bin/activate
    echo "Activated env_esmc_server"
elif [ -f "env_esmc/bin/activate" ]; then
    source env_esmc/bin/activate
    echo "Activated env_esmc (local fallback)"
else
    echo "ERROR: No ESM-C venv found"
    exit 1
fi

# Ensure output directories exist
mkdir -p logs
mkdir -p data/processed/embeddings

export PYTHONUNBUFFERED=1

MODES="${MODES:-zero,impute_boundary,impute_bos_eos,pad_token}"
MODEL="esmc_300m"

echo "Starting ESM-C embedding ($(date))..."
echo "  Model: $MODEL"
echo "  Output: data/processed/embeddings/"
echo "  Modes: $MODES"

python src/tools/esm/embed_peptides_esmc.py \
    --out-dir data/processed/embeddings/ \
    --model "$MODEL" \
    --modes "$MODES"

echo "ESM-C embedding completed ($(date))."
