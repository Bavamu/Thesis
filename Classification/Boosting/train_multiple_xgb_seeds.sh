#!/bin/bash -l
#
#SBATCH -J boosting
#SBATCH -p normal
#SBATCH -w node03
#SBATCH -t 3-00:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=4G
#SBATCH -o /nethome/6281281/Thesis/boosting.%j.o
#SBATCH -e /nethome/6281281/Thesis/boosting.%j.e

cd /nethome/6281281/Thesis/Classification/Boosting/

module load parcels-dev
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate py312

regridded_values=("True" "False")
xgb_seeds=(26 37 78 93)

for regridded in "${regridded_values[@]}"; do
	for xgb_seed in "${xgb_seeds[@]}"; do
		echo "Running train.py with REGRIDDED=${regridded}, XGB_SEED=${xgb_seed}"
		srun --ntasks=1 --exclusive --nodes=1 \
			--export=ALL,REGRIDDED="${regridded}",XGB_SEED="${xgb_seed}",ADD_TO_FILENAME="XGB_seed=${xgb_seed}" \
			python3 train.py
	done
done