BATCH --job-name=vln    # Job name
#SBATCH --partition=gpu
#SBATCH --ntasks=1                    # Run on a single CPU
#SBATCH --cpus-per-task=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:a40:2
#SBATCH --mem=24gb                     # Job memory request
#SBATCH --time=48:00:00               # Time limit hrs:min:sec
#SBATCH --output=./slurm_output/%j.log   # Standard output and error log

#export NCCL_P2P_DISABLE=1
export OMP_NUM_THREADS=2 #$SLURM_CPUS_PER_TASK

MASTER_PORT=47768
NODE_RANK=0
NUM_GPUS=2
CUDA_VISIBLE_DEVICES='0, 5' python -m torch.distributed.launch \
	    --nproc_per_node=${NUM_GPUS} --node_rank $NODE_RANK --master_port ${MASTER_PORT} \
	        pretrain_src/main_r2r.py --world_size ${NUM_GPUS} \
		    --model_config pretrain_src/config/rxr_xlm_model_config.json \
		        --config pretrain_src/config/pretrain_rxr.json \
			    --output_dir datasets/RxR/exprs/pretrain/cmt-vitbase-6tasks_b64

#CUDA_VISIBLE_DEVICES='2' python \
	#    pretrain_src/main_r2r.py --world_size ${NUM_GPUS} \
	#    --model_config pretrain_src/config/rxr_xlm_model_config.json \
	#    --config pretrain_src/config/pretrain_rxr.json \
	#    --output_dir datasets/RxR/exprs/pretrain/cmt-vitbase-6tasks_b64
