#!/bin/bash -l
#
#SBATCH -J RF_dask_Pandas
#SBATCH -p normal
#SBATCH -t 3-00:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=2G
#SBATCH -o /nethome/6281281/Thesis/RF_dask_Pandas.%j.o
#SBATCH -e /nethome/6281281/Thesis/RF_dask_Pandas.%j.e

cd /nethome/6281281/Thesis/Classification/RandomForest/

module load parcels-dev
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ml_py312

srun --ntasks=1 --exclusive --nodes=1 python3 RF_dask_Pandas.py



