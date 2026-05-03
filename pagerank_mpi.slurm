#!/bin/bash
#SBATCH -J pagerank_mpi
#SBATCH -o pagerank_mpi.%j.out
#SBATCH -e pagerank_mpi.%j.err
#SBATCH -N 1
#SBATCH --ntasks=5
#SBATCH --time=00:20:00
#SBATCH --partition=debug-28core

set -euo pipefail

module purge
module load python/3.9.7
module load mpich

export HYDRA_LAUNCHER=fork
source ~/mpi_env_mpich/bin/activate

echo "Job ID    : $SLURM_JOB_ID"
echo "Node      : $(hostname)"
echo "Start     : $(date)"
echo "--------------------------------------"

INPUT="/gpfs/projects/AMS598/projects2025_data/project2_data"
OUTDIR="/gpfs/projects/AMS598/class2025/Kakkera_Poojitha/project2_outputs"
mkdir -p "$OUTDIR"

mpiexec -launcher fork -n 5 python -u pagerank_mpi.py \
    --input  "$INPUT"  \
    --outdir "$OUTDIR" \
    --beta   0.9       \
    --iters  4

echo "--------------------------------------"
echo "End : $(date)"
