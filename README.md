# QuALITY: Extended Baselines

This repository is Yuan Huang's extended baseline implementation for the **QuALITY** benchmark — *Question Answering with Long Input Texts, Yes!* (Pang et al., 2021/2022). It builds on the [original QuALITY repo](https://github.com/nyu-mll/quality) with additional models, training pipelines, and ablation experiments.

## Contributions (Yuan Huang, 2022–2023)

### DPR + Multichoice Joint Model
Modified the input representation from question-only to `(context + question + all options)`, enabling a joint retrieval-then-classification pipeline. Each answer option is encoded **in parallel** against the shared retrieved context + question and then scored, rather than relying on the question alone. This lifted multiple-choice accuracy by **~20%** over the question-only baseline (see [Results](#results)). Change introduced in commit `1409897`; see `baselines/lrqa/preproc/extraction.py` and `baselines/lrqa/preproc/qualityFormat.py`.

### RACE Cross-Task Training
Added support for pre-training and transfer evaluation on the RACE dataset before fine-tuning on QuALITY:
- `baselines/lrqa/preproc/race_preproc.py` — RACE dataset preprocessing
- `baselines/lrqa/preproc/race_question_only.py` — question-only RACE variant
- Shell scripts: `race_dpr_deberta_base.sh`, `race_dpr_roberta.sh`, `test_race_on_quality.sh`

### Extraction CLI and Query-Type Ablations
`baselines/lrqa/preproc/extraction_main.py` provides a CLI for extractive context selection with scorer options:
- `--scorer`: `rouge`, `fasttext`, `dpr`
- `--query_type`: `question`, `oracle_answer`, `oracle_question_answer`, `false_opt_0/1/2`

The oracle and false-option query types support ablation studies on what retrieval signal matters.

### Context-Only Baseline
`baselines/lrqa/context_only.py` generates a context-only variant of the data (empty queries) to measure how much the model relies on the question vs. the passage alone.

### Model Architecture Utilities
- `baselines/lrqa/utils/model_tweaks.py` — model surgery helpers (e.g., weight initialization, layer manipulation)
- `baselines/lrqa/utils/create_multi_task.py` — multi-task dataset creation combining QuALITY and RACE examples
- `baselines/lrqa/preproc/this_io.py` — I/O helpers (read/write jsonl, json)

### Training Scripts
Comprehensive Slurm/bash scripts in `baselines/scripts/` covering:

| Model | Script |
|---|---|
| DeBERTa-base | `deberta_base.sh`, `dpr_deberta_base.sh` |
| DeBERTa-large | `dpr_deberta_large.sh` |
| RoBERTa-base/large | `dpr_roberta_base.sh`, `dpr_roberta_large.sh` |
| LongT5 | `longT5.sh` |
| LED | `led.sh` |
| Longformer | `longformer.sh`, `mc_longformer.sh` |
| ALBERT | `albert_base.sh` |
| T5-base | `t5base.sh`, `dpr_t5.sh` |
| GTR-T5-base | `extraction_gtr.sh` |

### GTR-T5-base Extraction Results
Pre-computed GTR-T5-base extraction outputs (sentence scores, chosen indices, processed splits) are in `data/gtr-t5-base_question/`.

### Result Analysis
`baselines/lrqa/result_analysis.py` — plots training/eval loss curves from HuggingFace `trainer_state.json`.

---

## Results

> **Headline:** reformulating the input as `(context + question + all options)` with per-option parallel encoding improved multiple-choice QA accuracy by **~20%** over the question-only baseline.

| Setup | Model | Split | Accuracy |
|---|---|---|---|
| Question-only baseline | TODO | QuALITY dev | TODO |
| + DPR context + parallel per-option encoding | TODO | QuALITY dev | TODO |

<!-- TODO(Yuan): fill in the exact baseline vs. improved accuracy, the model (e.g. DeBERTa-base), and the split. The ~20% figure is from your own runs — replace the placeholders with the real numbers before citing. -->

---

## Original Dataset

**QuALITY v1.0.1** — long-document multiple-choice QA with ~50 tokens average question length and articles averaging 5,000 words.

Download: [QuALITY.v1.0.1.zip](https://github.com/nyu-mll/quality/blob/main/data/v1.0.1/QuALITY.v1.0.1.zip)

Key data fields:
- `article`: HTML source text (use `baselines/lrqa/preproc/preprocess_html.py` to strip)
- `questions[].gold_label`: majority-vote gold answer (1-indexed)
- `questions[].difficult`: `1` if >50% of speed-annotators got it wrong (hard subset)

See the [original README](https://github.com/nyu-mll/quality) for the full data schema.

## Setup

```bash
pip install transformers datasets torch
```

## Running Extraction

```bash
python baselines/lrqa/preproc/extraction_main.py \
  --input_base_path data/v1.0.1/ \
  --output_base_path data/dpr_question/ \
  --scorer dpr \
  --query_type question
```

## Running Training (DeBERTa + DPR)

```bash
bash baselines/scripts/dpr_deberta_base.sh
```

## Paper

Pang et al., *QuALITY: Question Answering with Long Input Texts, Yes!*, NAACL 2022.
[arXiv:2112.08608](https://arxiv.org/abs/2112.08608)

```bibtex
@inproceedings{pang2022quality,
  title={{QuALITY}: Question Answering with Long Input Texts, Yes!},
  author={Pang, Richard Yuanzhe and Parrish, Alicia and Joshi, Nitish and Nangia, Nikita and
          Phang, Jason and Chen, Angelica and Padmakumar, Vishakh and Ma, Johnny and
          Thompson, Jana and He, He and Bowman, Samuel R.},
  booktitle={NAACL},
  year={2022}
}
```

## Related Research

- **Vision-and-Language Navigation (VLN)** — co-authored research paper. TODO(Yuan): add paper title and link <!-- e.g. [Title](https://arxiv.org/abs/XXXX.XXXXX) -->.
