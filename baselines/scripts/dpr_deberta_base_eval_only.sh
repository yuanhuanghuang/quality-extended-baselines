#!/bin/bash
cd /home/yuanhuang/quality2/quality/baselines
#microsoft/deberta-v3-base
EXPDIR=/home/yuanhuang/quality2/quality/baselines/models/dpr_deberta_base_extraction_oracle_answer_do_eval_only
GRAD_ACCUM_STEPS=4
python -m pdb lrqa/run_lrqa.py \
    --model_name_or_path /home/yuanhuang/quality2/quality/baselines/models/dpr_deberta_base_lr1e5_epoch20/checkpoint-last \
    --model_mode mc \
    --task_base_path /home/yuanhuang/quality2/quality/data/dpr_extraction_oracle_answer  \
    --task_name custom \
    --output_dir ${EXPDIR} \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 16 \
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
    --gradient_accumulation_steps ${GRAD_ACCUM_STEPS} \
