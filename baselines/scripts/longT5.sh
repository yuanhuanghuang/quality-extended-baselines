cd /home/yuanhuang/quality2/quality/baselines
#microsoft/deberta-v3-base
EXPDIR=/home/yuanhuang/quality2/quality/baselines/models/longT5-dpr_extraction_question
GRAD_ACCUM_STEPS=16
CUDA_VISIBLE_DEVICES=0 python -m pdb lrqa/run_lrqa.py \
    --model_name_or_path google/long-t5-local-base \
    --model_mode encoder-decoder \
    --task_name custom \
    --task_base_path  /home/yuanhuang/quality2/quality/data/dpr_extraction_question \
    --output_dir ${EXPDIR} \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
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
