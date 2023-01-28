#!/bin/bash -l
#SBATCH --job-name=longt5   # Job name
#SBATCH --ntasks=1                    # Run on a single CPU
#SBATCH --cpus-per-task=4
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:6000:1
#SBATCH --mem=30gb                     # Job memory request
#SBATCH --time=3-0:00:00               # Time limit hrs:min:sec
#SBATCH --output=/home/yuanhuang/quality_yuan/baselines/scripts/slurm_output/%j.log   # Standard output and error log

#!/bin/bash
cd /home/yuanhuang/quality_yuan/baselines
export PYTHONPATH=/home/yuanhuang/quality_yuan/baselines:${PYTHONPATH} 
#microsoft/deberta-v3-base
#dpr_question_sentence_transformer
EXPDIR=/home/yuanhuang/quality_yuan/baselines/models/gtr-t5base_deberta-base
GRAD_ACCUM_STEPS=4
python -m pdb lrqa/run_lrqa.py \
    --model_name_or_path microsoft/deberta-v3-base\
    --model_mode mc \
    --task_base_path  /home/yuanhuang/quality_yuan/data/gtr-t5-base_question  \
    --task_name custom \
    --output_dir ${EXPDIR} \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 16 \
    --do_train \
    --do_eval \
    --learning_rate 1e-5\
    --max_seq_length 512 \
    --evaluation_strategy steps \
    --eval_steps 50 \
    --save_strategy no \
    --warmup_steps 316 \
    --num_train_epochs 10 \
    --logging_steps 50 \
    --logging_dir ${EXPDIR} \
    --gradient_accumulation_steps ${GRAD_ACCUM_STEPS} 
