cd /home/yuanhuang/quality2/quality/baselines
#python -m pdb  lrqa/preproc/extraction_main.py \
	OUTDIR=/home/yuanhuang/quality2/quality/data/dpr_question_window_300_word_3500
python -m pdb  lrqa/preproc/qualityFormat.py \
	--input_base_path /home/yuanhuang/quality2/quality/data/v1.0.1 \
        --output_base_path ${OUTDIR} \
        --scorer dpr \
	--query_type question \
	--max_word_count 3500
	--sliding_window \
	--window_size 300 
cp resources/example_jsonl_task/test.jsonl ${OUTDIR}
cp resources/example_jsonl_task/config.json ${OUTDIR}
