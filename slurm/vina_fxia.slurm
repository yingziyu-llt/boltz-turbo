#!/bin/bash
#SBATCH --job-name=fxia2025-vina
#SBATCH --partition=cn-short
#SBATCH --account=lhlai_g1
#SBATCH --qos=lhlaicns
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --output=/lustre3/lhlai_pkuhpc/llt/boltz2_acclerate/results/fxia2025_vina/slurm-%j.out
#SBATCH --error=/lustre3/lhlai_pkuhpc/llt/boltz2_acclerate/results/fxia2025_vina/slurm-%j.err

set -euo pipefail
export PATH=/lustre3/lhlai_pkuhpc/llt/.micromamba/envs/fap-docking/bin:$PATH
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENMM_CPU_THREADS=1
export OPENMM_PLUGIN_DIR=/dev/null

cd /lustre3/lhlai_pkuhpc/llt/boltz2_acclerate
mkdir -p results/fxia2025_vina
python -u experiments/exp_vina_fxia.py \
    --labels-csv data/fxia_2025/fxia_labels.csv \
    --receptor-source data/fxia_2025/6TS6.pdb \
    --dir results/fxia2025_vina
