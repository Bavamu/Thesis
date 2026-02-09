#!/bin/bash -l
#
#SBATCH -J confusion_matrix
#SBATCH -p normal
#SBATCH -t 3-00:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=4G
#SBATCH -o /nethome/6281281/Thesis/confusion_matrix.%j.o
#SBATCH -e /nethome/6281281/Thesis/confusion_matrix.%j.e

cd /nethome/6281281/Thesis/Classification/

module load parcels-dev
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ml_py312

srun --ntasks=1 --exclusive --nodes=1 python3 confusion_matrix.py