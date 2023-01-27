#!/bin/bash
cd /home/yuanhuang/quality2/quality/baselines
#microsoft/deberta-v3-base
#dpr_question_sentence_transformer
EXPDIR=/home/yuanhuang/quality2/quality/baselines/models/dpr_extraction_albert_base-RACE-ep2
GRAD_ACCUM_STEPS=4
python -m pdb lrqa/run_lrqa.py \
    --model_name_or_path albert-base-v2\
    --model_mode mc \
    --task_base_path  /home/yuanhuang/quality2/quality/data/RACE  \
    --task_name custom \
    --output_dir ${EXPDIR} \
    --per_device_train_batch_size 2 \
    --per_device_eval_batch_size 16 \
    --do_train \
    --do_eval \
    --learning_rate 1e-5\
    --max_seq_length 512 \
    --evaluation_strategy steps \
    --eval_steps 50 \
    --save_strategy no \
    --warmup_steps 1000 \
    --num_train_epochs 2 \
    --logging_steps 50 \
    --logging_dir ${EXPDIR} \
    --gradient_accumulation_steps ${GRAD_ACCUM_STEPS} 
