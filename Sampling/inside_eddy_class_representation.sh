#!/bin/bash -l
#
#SBATCH -J inside_eddy_class_representation
#SBATCH -p normal
#SBATCH -t 3-00:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=2G
#SBATCH -o /nethome/6281281/Thesis/inside_eddy_class_representation.%j.o
#SBATCH -e /nethome/6281281/Thesis/inside_eddy_class_representation.%j.e

cd /nethome/6281281/Thesis/

module load parcels-dev
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate parcels-shared

srun --ntasks=1 --exclusive --nodes=1 python3 inside_eddy_class_representation.py
