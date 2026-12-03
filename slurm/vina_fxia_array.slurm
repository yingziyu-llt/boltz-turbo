#!/bin/bash
#SBATCH --job-name=fxia2025-vina-arr
#SBATCH --partition=cn-short
#SBATCH --account=lhlai_g1
#SBATCH --qos=lhlaicns
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=5
#SBATCH --array=0-20
#SBATCH --time=00:40:00
#SBATCH --output=/lustre3/lhlai_pkuhpc/llt/boltz2_acclerate/results/fxia2025_vina/arr-%A_%a.out
#SBATCH --error=/lustre3/lhlai_pkuhpc/llt/boltz2_acclerate/results/fxia2025_vina/arr-%A_%a.err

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
    --receptor-pdbqt results/fxia2025_vina/6TS6_chain_A.pdbqt \
    --dir results/fxia2025_vina \
    --shard-index "${SLURM_ARRAY_TASK_ID}" \
    --num-shards 21 \
    --no-serial-sample
