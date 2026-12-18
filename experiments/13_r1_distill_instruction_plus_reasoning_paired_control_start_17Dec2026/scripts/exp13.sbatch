#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -t 04:00:00
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -J exp13
#SBATCH -o /scratch/users/brando9/at4266/exp13-%j.out
set -x
export HF_HOME=/scratch/users/brando9/at4266/hf HF_HUB_OFFLINE=1
module load py-vllm/0.19.1_py314 2>&1 | tail -2
nvidia-smi --query-gpu=name,memory.total --format=csv
python3 -c "import vllm;print(vllm.__version__)"
M=/scratch/users/brando9/at4266/hf/hub/models--deepseek-ai--DeepSeek-R1-Distill-Qwen-7B/snapshots/09db661939bdd5a289fea1b3c7cbd4c555562bca
R=/scratch/users/brando9/at4266/free-energy
cd $R && git pull -q --rebase && git log -1 --format=%h
E=$R/experiments/13_r1_distill_instruction_plus_reasoning_paired_control_start_17Dec2026
mkdir -p $E/results
python3 -I $E/scripts/run_gen.py --model $M --out $E/results/raw_${MODE:-full}.jsonl ${LIMIT:+--limit $LIMIT}
