#!/bin/bash
#SBATCH -J xgb_1node
#SBATCH -p normal
#SBATCH -t 04:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=0
#SBATCH -o slurm-%j.out
#SBATCH -e slurm-%j.err

module load python
source activate myenv   # or conda activate ...

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

srun python train_xgb.py
