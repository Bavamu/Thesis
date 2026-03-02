#!/bin/bash -l
#
#SBATCH -J regrid
#SBATCH -p normal
#SBATCH -w node05
#SBATCH -t 3-00:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=5G
#SBATCH -o /nethome/6281281/Thesis/regrid.%j.o
#SBATCH -e /nethome/6281281/Thesis/regrid.%j.e

cd /nethome/6281281/Thesis/DataExploration/Source

module load parcels-dev
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate parcels-shared-clone

srun --ntasks=1 --nodes=1 python3 regrid.py