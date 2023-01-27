#!/bin/bash
cd /home/yuanhuang/quality2/quality/baselines
EXPDIR=/home/yuanhuang/quality2/quality/baselines/models/dpr_roberta_large_lr1e-5
GRAD_ACCUM_STEPS=8
python -m pdb lrqa/run_lrqa.py \
    --model_name_or_path roberta-large \
    --model_mode mc \
    --task_base_path /home/yuanhuang/quality2/quality/data/dpr_extraction \
    --task_name custom \
    --output_dir ${EXPDIR} \
    --per_device_train_batch_size 2 \
    --per_device_eval_batch_size 8 \
    --learning_rate 1e-5 \
    --do_train \
    --do_eval \
    --max_seq_length 512 \
    --evaluation_strategy steps \
    --eval_steps 50 \
    --save_strategy no \
    --warmup_steps 316 \
    --num_train_epochs 8 \
    --logging_steps 50 \
    --logging_dir ${EXPDIR} \
    --gradient_accumulation_steps ${GRAD_ACCUM_STEPS} \
