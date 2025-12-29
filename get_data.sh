#!/bin/bash -l
#
#SBATCH -J get_data
#SBATCH -p normal
#SBATCH -t 3-00:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH -o /nethome/6281281/Thesis/get_data.%j.o
#SBATCH -e /nethome/6281281/Thesis/get_data.%j.e

cd /nethome/6281281/Thesis/

module load parcels-dev
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate parcels-shared-clone

srun --ntasks=1 --exclusive --nodes=1 python3 get_data.py
