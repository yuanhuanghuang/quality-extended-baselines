#!/bin/bash -l
#SBATCH --job-name=longt5   # Job name
#SBATCH --ntasks=1                    # Run on a single CPU
#SBATCH --cpus-per-task=4
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:2
#SBATCH --nodelist=allegro-adams
#SBATCH --mem=32gb                     # Job memory request
#SBATCH --time=3-0:00:00               # Time limit hrs:min:sec
#SBATCH --output=/home/yuanhuang/quality_yuan/baselines/scripts/slurm_output/%j.log   # Standard output and error log

cd /home/yuanhuang/quality_yuan/baselines

export PYTHONPATH=/home/yuanhuang/quality_yuan/baselines:${PYTHONPATH} 
#microsoft/deberta-v3-base
#dpr_question_sentence_transformer
EXPDIR=/home/yuanhuang/quality2/quality/baselines/models/deberta_adams_try
GRAD_ACCUM_STEPS=2
CUDA_VISIBLE_DEVICES= python lrqa/run_lrqa.py \
    --model_name_or_path microsoft/deberta-v3-base\
    --input_mode concat\
    --model_mode mc \
    --task_base_path    /home/yuanhuang/quality_yuan/data/gtr-t5-base_question \
    --task_name custom \
    --output_dir ${EXPDIR} \
    --per_device_train_batch_size 16 \
    --per_device_eval_batch_size 16 \
    --do_train \
    --do_eval \
    --save_steps 1000 \
    --save_total_limit 5 \
    --learning_rate 1e-5\
    --max_seq_length 512 \
    --evaluation_strategy steps \
    --eval_steps 1000 \
    --save_strategy no \
    --warmup_steps 2000 \
    --num_train_epochs 1 \
    --logging_steps 1000 \
    --logging_dir ${EXPDIR} \

