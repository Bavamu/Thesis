#!/bin/bash -l
#
#SBATCH -J sample_observations_time
#SBATCH -p normal
#SBATCH -w node05
#SBATCH -t 3-00:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=20G
#SBATCH -o /nethome/6281281/Thesis/Sampling/logs/sample_observations_time.%j.o
#SBATCH -e /nethome/6281281/Thesis/Sampling/logs/sample_observations_time.%j.e
cd /nethome/6281281/Thesis/Sampling/

module load parcels-dev
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate parcels-shared-clone

srun --ntasks=1 --nodes=1 python3 sample_observations_time.py
