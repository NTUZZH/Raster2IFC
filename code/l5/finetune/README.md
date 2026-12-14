# Fine-tuning of the customized interpreter

This folder trains the low-rank adapters (LoRA) of the customized interpreter: an open-weight vision-language model
that answers the detect and trace calls of the pipeline in their reply format. The three adapters of the paper
(Qwen3.5-9B, Gemma 4 12B and GLM-4.6V-Flash) are release assets; this code reproduces them and trains new ones.

| File | Role |
|---|---|
| `fetch_train_entries.py`, `zipranges.py` | fetch `model.svg` and `F1_scaled.png` of CubiCasa5K training plans from the public archive by HTTP range requests |
| `cubicasa_svg.py` | read a CubiCasa5K `model.svg` and rasterize its official label map |
| `make_records.py` | CubiCasa5K labels to IR targets: the detect and trace replies of each plan, in the frame of the image the pipeline sends |
| `make_records_rendered.py` | the same records for drawings rendered from IFC models (reference geometry in `gt/`) |
| `images.py` | re-create the image the pipeline sends for one call |
| `build_dataset.py` | training and validation conversations from the records |
| `model_specs.py` | the three base models: Hugging Face id and pinned revision, chat template, end token, adapter targets, parameter counts, serving flags |
| `spec_train.py`, `train_lora.py` | LoRA training |

## Environment
`requirements.txt` lists the versions. The base models are read from `$RASTER2IFC_MODELS/<folder>` (folders
`Qwen3.5-9B`, `gemma-4-12b-it`, `GLM-4.6V-Flash`, each the Hugging Face repository at the revision of
`model_specs.py`; `python -I model_specs.py show <key>` prints it). Each adapter of the paper was trained in bf16 on
one GPU with 48 GB of memory.

## Data
The CubiCasa5K archive (Zenodo record 2613548, CC BY-NC-SA 4.0) holds the split lists `train.txt`, `val.txt` and
`test.txt`. `data/finetune/sample_ids.txt` of this repository lists the 1,000 training-split plans of the paper in
draw order (seed 20261027): the first 50 are the validation plans, the other 950 the training plans.

    python -I fetch_train_entries.py --train-list train.txt --test-list test.txt --val-list val.txt \
        --split-ids ../../../data/split_ids.json --out cubicasa5k_train --meta finetune_meta
    python -I make_records.py --data cubicasa5k_train --ids ../../../data/finetune/sample_ids.txt --out records.jsonl
    python -I build_dataset.py --records records.jsonl --ids ../../../data/finetune/sample_ids.txt \
        --train-list train.txt --test-list test.txt --val-list val.txt --split-ids ../../../data/split_ids.json \
        --out finetune_data

`build_dataset.py` writes `train.jsonl` (1,900 conversations, one detect and one trace call per plan),
`val.jsonl` (100) and `dataset_stats.json`; `data/finetune/dataset_stats.json` holds the statistics of the paper's
build for comparison. For drawings rendered from IFC models, `make_records_rendered.py --sheets <tsv>` takes a TSV
with the columns plan_id, image, gt_dir, split, building, storey, tier, scale and noise.

## Training

    python -I train_lora.py --train finetune_data/train.jsonl --val finetune_data/val.jsonl --out lora_qwen
    python -I train_lora.py ... --spec gemma4_12b --out lora_gemma
    python -I train_lora.py ... --spec glm46v_flash --out lora_glm

The defaults are the settings of the paper: rank 32, alpha 64, dropout 0.05, AdamW at a learning rate of 1e-4 with a
linear warm-up over 5% of the steps and cosine decay, 2 epochs, 32,768 tokens per step, conversations up to 16,384
tokens, seed 20261027. The adapter of each epoch is written to `epoch<k>/`; the paper uses epoch 2.
`--expect-params N` stops before the first step when the trainable parameter count differs (64,487,424 for
Qwen3.5-9B, 130,023,424 for Gemma 4 12B, 95,191,040 for GLM-4.6V-Flash).

## Serving and reading
The pipeline reads through an OpenAI-compatible vLLM server (0.27.1):

    python -I model_specs.py serve-argv qwen35_9b --adapter <adapter folder>   # arguments of `vllm`
    python -I model_specs.py serve-env gemma4_12b                              # environment of the Gemma 4 server

The adapter is served under the name `served_ft` of its specification (`Qwen3.5-9B-ft`, `gemma-4-12b-it-ft`,
`GLM-4.6V-Flash-ft`). Then, from `code/l5`:

    python cli.py run --manifest <manifest.tsv> --run <name> --mode drafting --arm local \
        --base-url http://127.0.0.1:8000/v1 --model Qwen3.5-9B-ft --local-thinking off --context-len 32768 \
        --max-long-side 1000 --pad-square --local-temperature 0

Decoding rule of the paper: the fine-tuned adapters decode greedily (`--local-temperature 0`); the base models
without an adapter are read with the server's default sampling (no `--local-temperature`).

## Licences
The code is under the repository licence. The adapters are licensed under CC BY-NC-SA 4.0 with attribution to
CubiCasa5K (Kalervo et al., 2019, https://doi.org/10.1007/978-3-030-20205-7_3); each base model keeps its own licence
(Qwen3.5-9B and Gemma 4 12B: Apache License 2.0; GLM-4.6V-Flash: MIT License).
