#!/bin/bash
#SBATCH --job-name=SPUN_tile_gpu
#SBATCH --output=./scripts/logs/%x_%j.out
#SBATCH --error=./scripts/logs/%x_%j.err
#SBATCH --account=orchid
#SBATCH --partition=orchid
#SBATCH --qos=orchid
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --mem=32GB
#
################ Example SLURM submission script for JASMIN Orchid cluster. ################
#
# SPUN snow map for one full Sentinel-2 tile on a single GPU, with water and built-area masks
# (annual Esri 10 m LULC) and a true-colour image.
# Usage: sbatch predict_tile_gpu.sbatch [TILE] [DATE] [COMPOSITE_DAYS]
# NB: the logs/ folder must exist before submitting (SLURM does not create it).

# Default values for arguments (can be overridden on command line). Default tile is 30VVJ (Scotland), default date is 2026-05-26 (late spring), and default composite window is 0 days (no compositing).
TILE=${1:-30VVJ}
DATE=${2:-2026-05-26}
COMP=${3:-0}        # composite window (+/- days); use >0 if the tile is partial on DATE

export PYTHONNOUSERSITE=1
eval "$(micromamba shell hook --shell bash)"
micromamba activate name-of-your-env # adjust to your micromamba environment name

# Adjust the following paths to your local setup. 
REPO=/path/to/spun-dir
SCRIPT=$REPO/scripts/predict_s2_tile.py
MODEL=$REPO/SPUN.pt     # model path (adjust if necessary). Model can be downloaded from Zenodo: https://zenodo.org/records/20055817
OUT=/path/to/output/dir   # output directory (adjust as necessary)
CREDS=/path/to/ee-credentials/ee.json # path to Earth Engine credentials JSON file (adjust as necessary)

nvidia-smi --query-gpu=name,memory.total --format=csv

python -u -s $SCRIPT --tile $TILE --date $DATE --composite_days $COMP \
    --model_path $MODEL --credentials_path $CREDS --repo_root $REPO --output_dir $OUT \
    --device cuda --batch_size 64 --download_workers 8 \
    --water_mask --urban_mask --save_rgb
