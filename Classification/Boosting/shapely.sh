#!/bin/bash -l
#
#SBATCH -J xgb_shap
#SBATCH -p normal
#SBATCH -t 3-00:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4G
#SBATCH -o /nethome/6281281/Thesis/xgb_shap.%j.o
#SBATCH -e /nethome/6281281/Thesis/xgb_shap.%j.e

cd /nethome/6281281/Thesis/Classification/Boosting/

module load parcels-dev
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ml_py312

srun --ntasks=1 --exclusive --nodes=1 python3 shapely.py
