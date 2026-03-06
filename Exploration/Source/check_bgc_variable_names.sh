#!/bin/bash -l
#
#SBATCH -J check_bgc_variable_names
#SBATCH -p normal
#SBATCH -t 3-00:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4G
#SBATCH -o /nethome/6281281/Thesis/check_bgc_variable_names.%j.o
#SBATCH -e /nethome/6281281/Thesis/check_bgc_variable_names.%j.e

cd /nethome/6281281/Thesis/DataExploration/Source

module load parcels-dev
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate parcels-shared-clone

srun --ntasks=1 --nodes=1 python3 check_bgc_variable_names.py
