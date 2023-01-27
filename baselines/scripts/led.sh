cd /home/yuanhuang/quality2/quality/baselines
#microsoft/deberta-v3-basei
# allenai/led-base-16384
EXPDIR=/home/yuanhuang/quality2/quality/baselines/models/longformer_dpr_extraction_question
GRAD_ACCUM_STEPS=8
CUDA_VISIBLE_DEVICES=0 python -m pdb lrqa/run_lrqa.py \
    --model_name_or_path /home/yuanhuang/quality2/quality/baselines/pretrained_model/allenai_led-base-16384\
    --overwrite_output_dir \
    --model_mode led \
    --task_base_path  /home/yuanhuang/quality2/quality/data/longformer \
    --task_name custom \
    --output_dir ${EXPDIR} \
    --per_gpu_train_batch_size 2 \
    --per_gpu_eval_batch_size 1 \
    --do_train \
    --do_eval \
    --learning_rate 1e-5\
    --max_seq_length 8192 \
    --evaluation_strategy steps \
    --eval_steps 50 \
    --save_strategy no \
    --warmup_steps 316 \
    --num_train_epochs 10 \
    --logging_steps 50 \
    --logging_dir ${EXPDIR} \
    --gradient_accumulation_steps ${GRAD_ACCUM_STEPS} 
