#!/bin/bash

#!/bin/bash
#SBATCH --job-name=gene_gcn
#SBATCH --partition=public
#SBATCH --qos=class
#SBATCH --time=7:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:a100:2
#SBATCH --account=class_cse49471234fall2026
#SBATCH --output=gene_gcn_%j.out

# Load Required Software
ml mamba

# Activate our python environment
source activate cse494

# Run our script with a specified input data
cd cse559/src
python -m gnn.run_gnn