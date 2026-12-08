#!/bin/bash -l
# BU SCC: category-reference KL scoring (src/mvtec/category_prior.py) for seeds 0-2.
# Needs the pooled VAEs (scc_mvtec_pooled.sh) and the per-category VAEs at latent 1024
# (scc_mvtec.sh) in results/runs/. Encoding only, no training. All seeds go in one call
# because the script rewrites results/mvtec/data/category_prior.csv each time.
#
#     qsub scripts/scc_mvtec_category_prior.sh
#
#$ -N mvtec_category_prior
#$ -P cs599bg
#$ -l h_rt=1:00:00
#$ -pe omp 8
#$ -j y
#$ -cwd

set -e
if [ "$CONDA_DEFAULT_ENV" != "fall-2026-pyt" ]; then
    module load miniconda/23.1.0 academic-ml/fall-2026
    conda activate fall-2026-pyt
fi
export OMP_NUM_THREADS=${NSLOTS:-8}

python -m src.mvtec.category_prior --seeds 0 1 2
