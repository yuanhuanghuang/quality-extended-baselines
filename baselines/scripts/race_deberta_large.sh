HF_MODEL_NAME=microsoft/deberta-v3-large
BATCH_SIZE=1
GRAD_ACCUM_STEPS=16
EXP_FOL=/home/yuanhuang/quality2/quality/data
EXPDIR=/home/yuanhuang/quality2/quality/baselines/models/race_dpr_deberta_large
python lrqa/run_lrqa.py \
	--model_name_or_path ${HF_MODEL_NAME} \
	--model_mode mc \
	--max_seq_length 512 \
	--task_name custom \
	--task_base_path ${EXP_FOL}/RACE \
	--output_dir ${EXPDIR} \
      	--learning_rate 1e-5 \
      	--num_train_epochs 1 \
      	--warmup_ratio 0.1 \
      	--eval_steps 1000 \
      	--save_steps 1000 \
      	--save_total_limit 5 \
      	--save_strategy steps \
      	--evaluation_strategy steps \
      	--load_best_model_at_end \
      	--per_device_train_batch_size ${BATCH_SIZE} \
      	--per_device_eval_batch_size ${BATCH_SIZE} \
      	--gradient_accumulation_steps ${GRAD_ACCUM_STEPS} \
      	--do_train --do_eval --do_predict --predict_phases validation

