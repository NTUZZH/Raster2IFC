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
| `code/l5/l5/*/params.json`, `code/l5/l5/trace/prompts/` | Parameter files and prompts; their SHA-1 values are in `data/eval_manifest.json` |
| `code/renderer/` | Renders an IFC storey as an A3 drawing at 300 dpi, with a map from each drawn element to its IFC element |
| `schema/` | JSON schemas of the intermediate representation (`geometry-v1.json`) and of the check report (`report-v1.json`) |
| `data/` | Manifests of the test sets, and the source tables of the rendered drawings with licenses and checksums |

The archive `raster2ifc_test_set.zip`, attached to the [latest release](https://github.com/NTUZZH/Raster2IFC/releases/latest),
holds the 462 test drawings rendered from 17 public IFC models and 216 drawings of four holdout buildings, each with its
reference geometry (the source and license of each model are in `data/rendered/ATTRIBUTION.tsv` and
`data/rendered_holdout/ATTRIBUTION.tsv`), the per-drawing scores of the baseline and full pipelines on these
drawings (`results/<run>/`), and the data files of the tables cited in the paper's Supplementary Material
(`results/exhibits/`).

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
source model (`DATA_LICENSE.md`). Please cite the article above when using the code or the drawings (`CITATION.cff`).
