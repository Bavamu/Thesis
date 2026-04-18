#!/bin/bash -l
#
#SBATCH -J boosting
#SBATCH -p normal
#SBATCH -w node08
#SBATCH -t 3-00:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=4G
#SBATCH -o /nethome/6281281/Thesis/boosting.%j.o
#SBATCH -e /nethome/6281281/Thesis/boosting.%j.e

cd /nethome/6281281/Thesis/Classification/Boosting/

module load parcels-dev
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate thesis

regridded_values=("True" "False")
sampling_strategies=("equal class per time" "equal class")

for regridded in "${regridded_values[@]}"; do
	for sampling_strategy in "${sampling_strategies[@]}"; do
		echo "Running train.py with REGRIDDED=${regridded}, SAMPLING_STRATEGY=${sampling_strategy}"
		srun --ntasks=1 --exclusive --nodes=1 \
			--export=ALL,REGRIDDED="${regridded}",SAMPLING_STRATEGY="${sampling_strategy}" \
			python3 train.py
	done
done