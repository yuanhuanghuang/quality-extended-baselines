cd /home/yuanhuang/quality2/quality/baselines
#python -m pdb  lrqa/preproc/extraction_main.py \
	OUTDIR=/home/yuanhuang/quality2/quality/data/longformer
python -m pdb  lrqa/preproc/qualityFormat.py \
	--input_base_path /home/yuanhuang/quality2/quality/data/v1.0.1 \
        --output_base_path ${OUTDIR} \
	--longformer
cp resources/example_jsonl_task/test.jsonl ${OUTDIR}
cp /home/yuanhuang/quality2/quality/baselines/resources/example_jsonl_task/config.json ${OUTDIR}
