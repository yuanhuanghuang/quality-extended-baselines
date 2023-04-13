EXPDIR=/home/yuanhuang/quality/quality/models/mc_longformer
python -m pdb lrqa/run_lrqa.py \
	    --model_name_or_path microsoft/deberta-v3-base \
	        --model_mode mc \
		    --task_name cosmosqa \
		        --output_dir ${EXPDIR} \
			    --per_device_train_batch_size 8 \
			        --per_device_eval_batch_size 16 \
				    --gradient_accumulation_steps 1 \
				        --do_train \
					    --do_eval \
					        --overwrite_output_dir \
						    --evaluation_strategy steps \
						        --eval_steps 500 \
							    --save_strategy no \
							        --load_best_model_at_end \
								    --num_train_epochs 20
~                               
