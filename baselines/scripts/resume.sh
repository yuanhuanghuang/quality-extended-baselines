#!/bin/bash
cd /home/yuanhuang/quality_yuan/baselines
export PYTHONPATH=/home/yuanhuang/quality_yuan/baselines:${PYTHONPATH} 
#microsoft/deberta-v3-base
#dpr_question_sentence_transformer
EXPDIR=/home/yuanhuang/quality_yuan/baselines/models/deberta_quality_mnsp_sample50_ep1_gtr
GRAD_ACCUM_STEPS=4
python -m pdb lrqa/run_lrqa.py \
    --model_name_or_path /home/yuanhuang/quality_yuan/baselines/models/deberta_quality_mnsp_sample50_ep1/checkpoint-last\
    --input_mode concat\
    --model_mode mc \
    --task_base_path  /home/yuanhuang/quality_yuan/data/gtr-t5-base_question \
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
