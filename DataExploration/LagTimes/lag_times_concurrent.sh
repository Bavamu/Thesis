#!/bin/bash -l
#SBATCH -J lag_times
#SBATCH -p normal
#SBATCH -t 3-00:00:00
#SBATCH --ntasks=30
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=1G

#SBATCH -o /nethome/6281281/Thesis/Results/DataExploration/LagTimes/lag_times_%A_%a.out
#SBATCH -e /nethome/6281281/Thesis/Results/DataExploration/LagTimes/lag_times_%A_%a.err

set -euo pipefail
cd /nethome/6281281/Thesis/DataExploration/LagTimes

module load parcels-dev
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ml_py312

# variables=('conservative_temperature' 'absolute_salinity' 'zoo_meso' 'zoo_micro' 'alka' 'dia_Fe' 'CaCO3' 'CHL' 'dia_chl' 'dia_Fe2' 'DIC' 'DOC' 'dia_Si' 'Fe' 'GOC' 'GSI' 'CHL_nano' 'nanophyto_Fe' 'NH4' 'NO3' 'PP' 'O2' 'PAR' 'PH' 'dia' 'phyto' 'nanophyto' 'PO4' 'POC' 'Fe_small')
variables=('conservative_temperature' 'absolute_salinity')

for variable in "${variables[@]}"; do
  srun --exclusive -N1 -n1 -c1 python3 lag_times.py --variable "$variable" &
done

wait
echo "All variables finished."