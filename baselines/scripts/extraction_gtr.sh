cd /home/yuanhuang/quality_yuan/baselines
export PYTHONPATH=/home/yuanhuang/quality_yuan/baselines:${PYTHONPATH} 
#python -m pdb  lrqa/preproc/extraction_main.py \
	OUTDIR=../data/gtr-t5-base_question
python -m pdb  lrqa/preproc/qualityFormat.py \
	--input_base_path ../data/v1.0.1 \
        --output_base_path ${OUTDIR} \
        --scorer gtr \
	--query_type question \
cp resources/example_jsonl_task/test.jsonl ${OUTDIR}
cp resources/example_jsonl_task/config.json ${OUTDIR}
