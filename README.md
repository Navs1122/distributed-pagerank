# Distributed PageRank with MPI

Parallel implementation of the PageRank algorithm across a ~10M node web graph using 5 MPI ranks on the SeaWulf HPC cluster at Stony Brook University.

---

## What This Does

Computes PageRank scores for every node in a ~10 million node web graph, distributed across 5 MPI ranks. No intermediate files are written between processes — all communication happens via `MPI.Allreduce`.

---

## How It Works

Each iteration:
1. Each rank computes partial PageRank contributions for its assigned nodes
2. Dangling nodes (out-degree 0) are handled to preserve normalization
3. All contributions merged globally via `MPI.Allreduce`
4. PageRank vector re-normalized after each update

---

## Files

| File | Description |
|------|-------------|
| `pagerank_mpi.py` | Main distributed PageRank solver |
| `pagerank_mpi.slurm` | SLURM job script for SeaWulf HPC |
| `requirements.txt` | Python dependencies |
| `results/top10_pagerank.txt` | Top 10 ranked nodes from final run |

---

## Results

Runtime: ~8-10 minutes on SeaWulf (1 node, 5 MPI ranks)

| Rank | Node ID | PageRank Score |
|------|---------|---------------|
| 1 | 2817335 | 2.186196e-05 |
| 2 | 9423027 | 2.162894e-05 |
| 3 | 3465571 | 2.133396e-05 |
| 4 | 5132918 | 2.100575e-05 |
| 5 | 6813130 | 2.087437e-05 |

Rankings stabilized after iteration 3. Sum of all scores = 1.0

---

## How to Run

**On SeaWulf HPC:**
```bash
sbatch pagerank_mpi.slurm
```

**Locally (for testing):**
```bash
pip install mpi4py numpy
mpirun -np 5 python3 pagerank_mpi.py --input ./data --outdir ./outputs --beta 0.9 --iters 4
```

---

## Tech Stack

Python · mpi4py · NumPy · PageRank · MPI · SLURM · HPC

---

## Author
Sai Naveena Kode — AMS 598, Stony Brook University, Spring 2025
