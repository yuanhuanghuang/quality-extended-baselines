
cd /home/yuanhuang/quality_yuan/baselines
export PYTHONPATH=/home/yuanhuang/quality_yuan/baselines:${PYTHONPATH} 
#microsoft/deberta-v3-base
#dpr_question_sentence_transformer
EXPDIR=/home/yuanhuang/quality2/quality/baselines/models/deberta_try4
GRAD_ACCUM_STEPS=2
CUDA_VISIBLE_DEVICES=3,4,5 python lrqa/run_lrqa.py --model_name_or_path microsoft/deberta-v3-base\
    --input_mode concat\
    --model_mode mc \
    --task_base_path    /home/yuanhuang/quality_yuan/data/gtr-t5-base_question_prob \
    --task_name custom \
    --output_dir ${EXPDIR} \
    --per_device_train_batch_size 16 \
    --per_device_eval_batch_size 16 \
    --do_train \
    --do_eval \
    --learning_rate 1e-5\
    --max_seq_length 512 \
    --evaluation_strategy steps \
    --eval_steps 1000 \
    --save_strategy no \
    --warmup_steps 316 \
    --num_train_epochs 1 \
    --logging_steps 1000 \
    --logging_dir ${EXPDIR} \

