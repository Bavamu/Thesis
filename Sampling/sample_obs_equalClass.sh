#!/bin/bash -l
#
#SBATCH -J sample_observations_noTime
#SBATCH -p normal
#SBATCH -t 3-00:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --mem-per-cpu=40G
#SBATCH -o /nethome/6281281/Thesis/Sampling/logs/sample_observations_noTime.%j.o
#SBATCH -e /nethome/6281281/Thesis/Sampling/logs/sample_observations_noTime.%j.e

cd /nethome/6281281/Thesis/Sampling/

module load parcels-dev
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ml_py312

srun --ntasks=1 --exclusive --nodes=1 python3 sample_observations_noTime.py