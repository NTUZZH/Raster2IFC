# Raster2IFC

Raster2IFC converts a raster floor plan, either a scanned plan or a drawing exported from a CAD or BIM program, into an
IFC4 model. A replaceable semantic interpreter (a vision-language model, a trained floor-plan parser or a rule-based
wall extraction) writes the elements and the scale of the plan into an intermediate representation. Deterministic steps
then measure each wall on its drawn band, refine the wall axes, estimate the scale when the drawing shows no scale bar
or dimension, write the IFC4 model and check it against the source drawing for a review list.

This repository holds the code of the article "Raster2IFC: 2D-to-3D reconstruction of IFC models from raster floor
plans through vision-language interpretation and geometric measurement" by Ziheng Zhang, Yijing Chen and Wei Zhang.

## Contents

| Path | Content |
|---|---|
| `code/l5/` | The package `l5`, its command line `cli.py`, the scoring scripts (`scripts/`) and the tests (`tests/`) |
| `code/l5/l5/algorithms.py` | The two algorithms as separate entry points: DGWM (`dgwm`) and DGCA (`dgca`) |
| `code/l5/l5/*/params.json`, `code/l5/l5/trace/prompts/` | Parameter files and prompts; their SHA-1 values are in `data/eval_manifest.json` |
| `code/l5/finetune/` | Fine-tuning of the customized interpreter: CubiCasa5K labels to IR targets, conversations, LoRA training, model specifications with pinned revisions, serving (`finetune/README.md`) |
| `code/l5/scripts/render_filled.py`, `displace_ir.py`, `simple_alternatives.py`, `ablations/` | Test generators: solid-filled drawings, controlled displacement sets, the simple alternatives to wall axis fitting and the ablations of DGWM |
| `code/renderer/` | Renders an IFC storey as an A3 drawing at 300 dpi, with a map from each drawn element to its IFC element (`render_filled.py`: the solid-filled wall convention) |
| `schema/` | JSON schemas of the intermediate representation (`geometry-v1.json`) and of the check report (`report-v1.json`) |
| `data/` | Manifests of the test sets, the source tables of the rendered drawings with licenses and checksums, the displacement samples (`subset_S90_holdout.txt`, `subset_F54_test.txt`) and the fine-tuning sample (`finetune/sample_ids.txt`) |

The [latest release](https://github.com/NTUZZH/Raster2IFC/releases/latest) has four assets:

| Asset | Content |
|---|---|
| `raster2ifc_test_set.zip` | The 462 test drawings rendered from 17 public IFC models and 216 drawings of four holdout buildings, each with its reference geometry (the source and license of each model are in `data/rendered/ATTRIBUTION.tsv` and `data/rendered_holdout/ATTRIBUTION.tsv`); the per-drawing scores of the baseline and full pipelines on these drawings (`results/<run>/`); the data files of the tables and figures of the paper (`results/exhibits/`) |
| `raster2ifc_lora_qwen3.5-9b.zip` | LoRA adapter of Qwen3.5-9B (rank 32, trained on 950 CubiCasa5K plans) |
| `raster2ifc_lora_gemma-4-12b.zip` | LoRA adapter of Gemma 4 12B (same data and settings) |
| `raster2ifc_lora_glm-4.6v-flash.zip` | LoRA adapter of GLM-4.6V-Flash (same data and settings) |

Each adapter archive holds the weights, the adapter configuration with the base model's Hugging Face id and revision,
a model card, the base model's license and notice, and SHA-256 checksums.

## Installation

Tested with Python 3.14 on Linux.

```
python -m venv .venv && . .venv/bin/activate
pip install numpy scipy opencv-python-headless pillow shapely ifcopenshell matplotlib lxml jsonschema \
    openai anthropic pytest
curl -LO https://github.com/NTUZZH/Raster2IFC/releases/latest/download/raster2ifc_test_set.zip
unzip -q raster2ifc_test_set.zip
python -m pytest -q code/l5/tests
```

All commands run from the repository root.

## Converting a drawing

A manifest is a tab-separated file with the columns `plan_id`, `image`, `tier`, `scale` and `gt_dir`; the last three
may be empty. The VLM is called through an API whose key is read from the environment (`OPENAI_API_KEY` or
`ANTHROPIC_API_KEY`); `--arm local` calls any server with the OpenAI-compatible chat interface (`--model`, `--base-url`).

```
printf 'plan_id\timage\ttier\tscale\tgt_dir\nmy_plan\tpath/to/plan.png\t\t\t\n' > my_plan.tsv
python code/l5/cli.py run --manifest my_plan.tsv --run my_vlm --arm openai --cap 3.0
python code/l5/cli.py pipeline-from-state --manifest my_plan.tsv --source-run my_vlm --source-state refine2 \
    --run my_model --mode drafting --fit --scale-estimate
```

The second command runs the deterministic steps of the full pipeline: thickness measurement, wall axis fitting
(`--fit`, CAD-exported drawings only), scale estimation, the IFC4 writer and the consistency check. Use `--mode scan`
without `--fit` for scanned plans. The IFC model is written to `runs/my_model/ifc/<plan_id>/model.ifc` and the review
list to `runs/my_model/verify/<plan_id>/report.json`.

## DGWM: measuring the walls of an IR on the drawing

Drawing-Grounded Wall Metrology (Algorithm 1) takes an intermediate representation (IR) and its drawing. It measures
the thickness of every wall on its drawn band, under the drawing's wall convention, and on a CAD-exported drawing it
fits each wall axis to its band. `l5.algorithms.dgwm` is the Python entry point.

Worked example on the test drawing `auckland_fzk_haus_s0_tier1_200_clean` (unzip `raster2ifc_test_set.zip` first).
The IR is the drawing's reference geometry with every wall moved across its band by half a band width and its
thickness scaled by 1.5 (`displace_ir.py`); DGWM measures the walls again on the drawing:

```
P=auckland_fzk_haus_s0_tier1_200_clean; D=data/rendered/auckland_fzk_haus/storey_0/tier1/200/clean
echo $P > example_plan.txt
python code/l5/scripts/displace_ir.py make --manifest data/manifest_r2_full462.tsv --plans example_plan.txt \
    --d 0.5 --f 1.5 --runs-root runs --prefix example
python code/l5/cli.py dgwm --state-file runs/example_d0.5_f1.5/state/$P/refine2.json --image $D/sheet.png \
    --out runs/example/measured.json --mode drafting
```

The command prints the number of walls per measurement path and writes the measured IR. On this drawing the nine walls
start 10 to 12 px from their reference axes at about twice their reference thickness; after DGWM each axis lies within
0.6 px of its reference and each thickness within 1 px. `--wall-convention filled`
measures a drawing whose cut walls are solid bands, `--wall-convention auto` decides the convention from the drawing,
`--no-fit` runs the thickness measurement alone, and `--stated-scale N` sets a scale of 1:N stated by the user.

## DGCA: auditing an IFC model against its drawing

Drawing-Grounded Consistency Audit (Algorithm 2) renders the IFC model back at the tier and scale of the drawing
(CAD-exported drawings), scores the support of every element on the drawing and lists the flagged elements and the
unexplained ink for review. `l5.algorithms.dgca` is the Python entry point. Continuing the example:

```
python code/l5/cli.py build --state-file runs/example/measured.json --out runs/example/model.ifc
python code/l5/cli.py dgca --state-file runs/example/measured.json --image $D/sheet.png --ifc runs/example/model.ifc \
    --out runs/example/audit --mode drafting --tier tier1 --scale 200
```

`runs/example/audit/report.json` holds the check result and support score of every element and the review list
(schema `schema/report-v1.json`); `report.png` draws them on the sheet.

## The customized interpreter

The fine-tuned adapters read a drawing through an OpenAI-compatible vLLM server. With an adapter unzipped and the base
model downloaded at the revision of its model card (`code/l5/finetune/README.md` gives the environment):

```
python -I code/l5/finetune/model_specs.py serve-argv qwen35_9b --adapter raster2ifc_lora_qwen3.5-9b
# start `vllm` with the printed arguments, then:
printf 'plan_id\timage\ttier\tscale\tgt_dir\n%s\t%s/sheet.png\ttier1\t200\t%s/gt\n' $P $D $D > example.tsv
python code/l5/cli.py run --manifest example.tsv --run example_ft --mode drafting --arm local \
    --base-url http://127.0.0.1:8000/v1 --model Qwen3.5-9B-ft --local-thinking off --context-len 32768 \
    --max-long-side 1000 --pad-square --local-temperature 0
python code/l5/cli.py pipeline-from-state --manifest example.tsv --source-run example_ft --source-state refine2 \
    --run example_ft_full --mode drafting --fit --scale-estimate
```

The adapters decode greedily (`--local-temperature 0`), as in the paper. `code/l5/finetune/` rebuilds the training
data from CubiCasa5K and trains the three adapters.

## Test generators

| Generator | Command (from the repository root) |
|---|---|
| Solid-filled drawings of the test and holdout sets (same frame, noise and reference geometry as the outlined originals) | `python code/l5/scripts/render_filled.py --manifest data/manifest_r2_full462.tsv --out data/rendered_filled --ifc-root <folder of the source IFC files>`; then `pipeline-from-state ... --wall-convention filled` on `data/rendered_filled/manifest_filled.tsv` |
| Controlled displacement sets S90 (holdout, main grid) and F54 (test, outlined and filled) | `python code/l5/scripts/displace_ir.py make --manifest data/manifest_h1_rendered.tsv --plans data/subset_S90_holdout.txt --grid main --runs-root runs --prefix s90` (F54: `data/subset_F54_test.txt`, `--grid reduced`) |
| Simple alternatives to wall axis fitting | `python code/l5/scripts/simple_alternatives.py --manifest data/manifest_r2_full462.tsv --start-run runs/<stage-1 run> --method global_shift --param mode=chamfer R=6 --out runs/t_global_shift` (also `centroid_snap margin=4`, `paired_edge margin=6`, and `mask_fit mask=canvas margin=0` with `--mask-dir` naming the wall masks of a segmentation baseline) |
| Ablations of DGWM | `cd code/l5 && bash scripts/ablations/run_ablations.sh <source run>` |

The docstring of each script gives the definitions, the seeds and the parameters; the stage-1 run of the simple
alternatives is `pipeline-from-state` without `--fit` and `--scale-estimate`.

## Scoring another interpreter

Any interpreter can be scored on the same drawings through the intermediate representation.

1. Write one record per drawing in the format of `schema/geometry-v1.json` to
   `runs/<run>/state/<plan_id>/<state>.json`. The reference record of each test drawing (`gt/state.json`) shows the
   format.
2. Run the deterministic steps on these records with `pipeline-from-state` as above (`--source-run <run>
   --source-state <state>`), using the manifest of the test set.
3. Score the result:

```
python code/l5/scripts/score_run.py --run my_model --manifest data/manifest_r2_full462.tsv --states guarded \
    --out results/my_model
```

The scores include wall placement and thickness error in millimeters, floor area, and the precision and recall of the
review list. The reported runs to compare with are `results/r2_full` (baseline pipeline) and `results/r2_full_v2`
(full pipeline) on the test drawings (`data/manifest_r2_full462.tsv`), and `results/h1_rendered` and
`results/h1_rendered_v2` on the holdout group (`data/manifest_h1_rendered.tsv`). `code/l5/scripts/compare_runs.py`
gives paired per-drawing differences with bootstrap intervals over buildings.

## Drawings not in the archive

The sources of one holdout building and of the two independent sets allow no redistribution of derived drawings.
`data/rendered_holdout/IDENTIFIERS_ONLY.tsv` and the source tables (`data/*_sources.json`) give the URL and SHA-1 of
each source IFC file and the SHA-1 of each drawing. Place the source file at the path named in the rendering manifest
and regenerate:

```
export PYTHONPATH=code/l5
python -m l5.render.benchmark --manifest data/rendered_manifest_h1.json --out data/rendered_holdout --buildings kit_haus_g_h
python -m l5.render.gt_writer --manifest data/rendered_manifest_h1.json --root data/rendered_holdout
python code/l5/scripts/render_independent.py --manifest data/rendered_manifest_x1.json --out data/rendered_independent
python code/l5/scripts/render_independent.py --manifest data/rendered_manifest_x2.json --out data/rendered_independent_x2
```

The scanned plans come from CubiCasa5K and CVC-FP, which are downloaded from their publishers;
`code/l5/stage0_src/gt_raster.py` and `gt_raster_cvcfp.py` convert their annotations.

## License and citation

The code is released under the MIT License (`LICENSE`). The drawings and reference geometry follow the license of each
source model (`DATA_LICENSE.md`). The LoRA adapters are released under CC BY-NC-SA 4.0
(https://creativecommons.org/licenses/by-nc-sa/4.0/) with attribution to their training data, CubiCasa5K (Kalervo et
al., 2019, https://doi.org/10.1007/978-3-030-20205-7_3); each base model keeps its own license (Qwen3.5-9B and Gemma 4
12B: Apache License 2.0; GLM-4.6V-Flash: MIT License), included in the adapter archive. Please cite the article above
when using the code, the drawings or the adapters (`CITATION.cff`).
