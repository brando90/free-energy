#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -C "GPU_SKU:L40S|GPU_SKU:H100_SXM5"
#SBATCH -t 04:00:00
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -J exp13
#SBATCH -o /scratch/users/brando9/at4266/exp13-%j.out
# bf16 7B needs >=24 GB and bf16 support: L40S/H100 only (TITAN Xp 12 GB failed the first attempt).
set -x
export HF_HOME=/scratch/users/brando9/at4266/hf HF_HUB_OFFLINE=1
module load math py-vllm/0.19.1_py314 >/dev/null 2>&1
export PATH=$(echo $PATH | tr ":" "\n" | grep -v venvs | paste -sd:); hash -r   # module python, not the home venv
nvidia-smi --query-gpu=name,memory.total --format=csv
python3 -c "import vllm;print(vllm.__version__)"
M=/scratch/users/brando9/at4266/hf/hub/models--deepseek-ai--DeepSeek-R1-Distill-Qwen-7B/snapshots/09db661939bdd5a289fea1b3c7cbd4c555562bca
R=/scratch/users/brando9/at4266/free-energy
cd $R && git fetch -q origin main && git reset -q --hard origin/main && git log -1 --format=%h
E=$R/experiments/13_r1_distill_instruction_plus_reasoning_paired_control_start_17Dec2026
mkdir -p $E/results
python3 $E/scripts/run_gen.py --model $M --out $E/results/raw_${MODE:-full}.jsonl ${LIMIT:+--limit $LIMIT}
