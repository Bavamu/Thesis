#!/bin/bash -l

#SBATCH -p normal    
#SBATCH -J DASK_steps_workers    
#SBATCH -N 1
#SBATCH -n 10     
#SBATCH -c 1    
#SBATCH -t 00:30:00    

# Load the python version used to install Dask
#module load python
#source "$(conda info --base)/etc/profile.d/conda.sh"
# conda activate /nethome/6281281/.conda/envs/ml_py312
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /nethome/6281281/.conda/envs/ml_py312

# Check if conda environment is properly loaded
if [[ "$CONDA_DEFAULT_ENV" != "ml_py312" ]]; then
     echo "Error: Conda environment 'ml_py312' not activated."
     exit 1
fi

# # Source the python env 
# source "${DASK_VENV}/bin/activate"

## Dask configuration to store the scheduler file
# Define a base config directory for Dask inside the user's home directory
DASK_CONFIG="${HOME}/.dask"
# Create a job-specific configuration directory (if it doesn't exist already)
DASK_JOB_CONFIG="${DASK_CONFIG}/job_${SLURM_JOB_ID}"
mkdir -p ${DASK_JOB_CONFIG}
# Create environment variable which points to JSON file, which will be used by
# Dask to store and share scheduler information, allowing workers and client to connect
# to the to the correct scheduler instance for this particular SLURM job. This setup 
# helps avoid conflicts between multiple jobs running on the same cluster.
export SCHEDULER_FILE="${DASK_JOB_CONFIG}/scheduler.json"


# Number of tasks - 1 controller task - 1 python task
export NB_WORKERS=$((${SLURM_NTASKS}-2))


LOG_DIR="$(pwd)/logs/job_${SLURM_JOBID}"
mkdir -p ${LOG_DIR}

## Launch Dask scheduler on the current node (-w $(hostname)) 
# --interface "ib0" -> specify the network interface which Dask should use for communication
# The trailing & runs the entire command in the background, allowing the script to continue 
# executing subsequent commands without waiting for the scheduler process to finish.
srun -w $(hostname) --output=${LOG_DIR}/scheduler-%j-workers.out  --exclusive -N 1 -n 1 -c ${SLURM_CPUS_PER_TASK} \
     dask-scheduler  --scheduler-file "${SCHEDULER_FILE}"   &
sleep 10

#srun: runs ipengine on each other available core
srun --output=${LOG_DIR}/ipengine-%j-workers.out \
     --exclusive -n ${NB_WORKERS} -c ${SLURM_CPUS_PER_TASK} \
     --cpu-bind=cores dask-worker  \
     --label \
     --interface "ib0" \
     --scheduler-file "${SCHEDULER_FILE}"  &

sleep 25 

srun --output=${LOG_DIR}/code-%j-execution.out  --exclusive -N 1 -n 1 -c ${SLURM_CPUS_PER_TASK} python3 cluster_steps_workers.py
