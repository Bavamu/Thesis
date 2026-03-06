#!/bin/bash -l
#
#SBATCH -J lag_times
#SBATCH -p normal
#SBATCH -w node06
#SBATCH -t 3-00:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=8G
#SBATCH -o /nethome/6281281/Thesis/DataExploration/Autocorrelation/calculate_autocorrelation.%j.o
#SBATCH -e /nethome/6281281/Thesis/DataExploration/Autocorrelation/calculate_autocorrelation.%j.e

cd /nethome/6281281/Thesis/DataExploration/Autocorrelation

module load parcels-dev
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ml_py312

srun --ntasks=1 --nodes=1 python3 calculate_autocorrelation.py