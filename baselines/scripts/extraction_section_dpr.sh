#python -m pdb  lrqa/preproc/extraction_main.py \
OUTDIR=/home/yuanhuang/quality2/quality/data/dpr_extraction_seperate_answers_test
python -m pdb  lrqa/preproc/qualityFormat.py \
	--input_base_path /home/yuanhuang/quality2/quality/data/v1.0.1 \
        --output_base_path ${OUTDIR} \
        --scorer dpr \
	--query_type seperate_answers
cp resources/example_jsonl_task/test.jsonl ${OUTDIR}
cp resources/example_jsonl_task/config.json ${OUTDIR}
