#!/bin/bash
cd /home/yuanhuang/quality2/quality/baselines
EXPDIR=/home/yuanhuang/quality2/quality/baselines/models/dpr_deberta_base_race_pretrain_epoch1_temp2
GRAD_ACCUM_STEPS=4
python -m pdb lrqa/run_lrqa.py \
    --model_name_or_path /home/yuanhuang/quality2/quality/baselines/models/race_dpr_deberta_base/checkpoint-last \
    --model_mode mc \
    --task_base_path /home/yuanhuang/quality2/quality/data/dpr_extraction \
    --task_name custom \
    --output_dir ${EXPDIR} \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 16 \
    --do_train \
    --do_eval \
    --max_seq_length 512 \
    --evaluation_strategy steps \
    --eval_steps 50 \
    --save_strategy no \
    --num_train_epochs 5 \
    --logging_steps 50 \
    --logging_dir ${EXPDIR} \
    --gradient_accumulation_steps ${GRAD_ACCUM_STEPS} \
