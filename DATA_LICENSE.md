# Data licence

The MIT licence in `LICENSE` covers the code, the prompt templates, the parameter files, the schemas, the manifests and
lists of this repository and the score files of its release archive. It does not cover two groups of files. The rendered sheets and
ground-truth files in `data/rendered/` and `data/rendered_holdout/` (release archive
`raster2ifc_test_set.zip`) are drawings and labels derived from third-party IFC
models, and every one of them keeps the terms of the model it was derived from. Two files derived from CubiCasa5K
keep the CubiCasa5K terms (see
below).

## How the sheets relate to the source models

Each rendered sheet is one storey of a source model, cut at 1.2 m above the floor, drawn by the renderer in
`code/renderer` and degraded by a seeded scan model. The ground truth is read from the same model. The sheets are
therefore adaptations of the source models (a plan cut, converted to a raster drawing). Attribution to the source is
required wherever a sheet or a ground-truth file is reused. The file `ATTRIBUTION.tsv` in each sheet folder gives the
source and the terms of each model. The source IFC files themselves are not redistributed. Each is identified by its
source, file name and SHA-1 in the `index.jsonl` of its sheet folder and in the source tables under `data/`.

Each source model has one of three release categories. "Sheets and ground truth" means that the sheets and ground truth
are in the release archive. "Identifiers and script" means that the repository holds the storey identifiers, the SHA-1 of
the source file and of every sheet (`IDENTIFIERS_ONLY.tsv`) and the regeneration script, but not the sheets. This
category applies to every model whose source states no terms that cover derived drawings, and to all models of the
larger independent set. "Not released" applies to no model of the current sets.

## Rendered benchmark (`data/rendered/`)

The table is generated from `data/benchmark_sources.json`. The role is `test` for a model of the evaluation sets,
`development` for a model used only to set parameters, and `removed` for a model that was rendered and then excluded
from the evaluation.

<!-- BEGIN BUILDINGS -->
| Model | Name | Source | Terms as recorded | Role | Released as |
|---|---|---|---|---|---|
| `auckland_convenience_store` | Convenience store (Renga) | Auckland Open IFC Model Repository | Research use confirmed by the repository maintainers | test | sheets and ground truth |
| `auckland_digitalhub` | DigitalHub | Auckland Open IFC Model Repository | Research use confirmed by the repository maintainers | test | sheets and ground truth |
| `auckland_fzk_haus` | FZK-Haus | Auckland Open IFC Model Repository | cc-by-3.0 (archived model page); KIT: unrestricted use, source credited | test | sheets and ground truth |
| `auckland_holter_tower` | Holter Tower | Auckland Open IFC Model Repository | cc-by-3.0 (archived model page) | test | sheets and ground truth |
| `auckland_institute_var2` | Institute (variant 2) | Auckland Open IFC Model Repository | cc-by-3.0 (archived model page); KIT statement presumed, not confirmed | test | sheets and ground truth |
| `auckland_office_cv2` | Office model CV2 | Auckland Open IFC Model Repository | Research use confirmed by the repository maintainers | test | sheets and ground truth |
| `auckland_rac_advanced_sample` | Revit advanced sample project | Auckland Open IFC Model Repository | Research use confirmed by the repository maintainers | test | sheets and ground truth |
| `auckland_smiley_west` | Smiley West | Auckland Open IFC Model Repository | cc-by-3.0 (archived model page) | test | sheets and ground truth |
| `auckland_trapelo` | Trapelo | Auckland Open IFC Model Repository | cc-by-sa-3.0 (archived model page) | test | sheets and ground truth |
| `auckland_ufcspa` | UFCSPA | Auckland Open IFC Model Repository | cc-by-3.0 (archived model page) | test | sheets and ground truth |
| `bs_clinic` | Medical-dental clinic | buildingSMART community samples | CC BY 4.0 (repository LICENSE) | test | sheets and ground truth |
| `bs_esplanades` | Esplanades | buildingSMART community samples | CC BY 4.0 (repository LICENSE) | test | sheets and ground truth |
| `bs_gymzaal_amersfoort` | Gymzaal Amersfoort | buildingSMART community samples | CC BY 4.0 (repository LICENSE) | test | sheets and ground truth |
| `bs_molio` | Molio | buildingSMART community samples | CC BY 4.0 (repository LICENSE) | test | sheets and ground truth |
| `gni_project_1` | GNI project 1 | TUM GNI BIM Dataset | CC BY 4.0 (dataset LICENSE and README) | test | sheets and ground truth |
| `gni_project_4` | GNI project 4 | TUM GNI BIM Dataset | CC BY 4.0 (dataset LICENSE and README) | test | sheets and ground truth |
| `schependomlaan` | Schependomlaan | Schependomlaan data set (TU Eindhoven) | CC BY 4.0 (LICENSE.MD); owners permitted scientific and academic use | test | sheets and ground truth |
| `bs_duplex` | Duplex Apartment | buildingSMART community samples | CC BY 4.0 (repository LICENSE) | development | sheets and ground truth |
| `gni_student_building` | GNI student building | TUM GNI BIM Dataset | CC BY 4.0 (dataset LICENSE and README); models provided as is | development | sheets and ground truth |
| `auckland_svaleveien8` | Svaleveien 8 | Auckland Open IFC Model Repository | cc-by-3.0 (archived model page); original owner not stated | removed | sheets and ground truth |
<!-- END BUILDINGS -->

The sources are the Auckland Open IFC Model Repository (https://openifcmodel.cs.auckland.ac.nz), the buildingSMART
community sample files (https://github.com/buildingsmart-community/Community-Sample-Test-Files), the TUM GNI BIM Dataset
(https://doi.org/10.5281/zenodo.19722011) and the Schependomlaan data set of TU Eindhoven
(https://github.com/openBIMstandards/Archive-DataSetSchependomlaan).

## Holdout group (`data/rendered_holdout/`)

The table is generated from `data/holdout_sources.json`, which also gives the URL, the rights holder and the citation of
each model.

<!-- BEGIN HOLDOUT -->
| Model | Name | Source | Terms as recorded | Role | Released as |
|---|---|---|---|---|---|
| `tuwien_custom_escape_test` | Custom Escape Route Test Model (TU Wien) | TU Wien Research Data repository, Custom Escape Route Test Model | CC BY 4.0 | holdout | sheets and ground truth |
| `nibs_office_building` | Common BIM Files, Office Building (NIBS) | National Institute of Building Sciences, Common BIM Files (WBDG), Office Building architectural model | Publisher's terms: copy, distribute, display and derive, with academic citation of the source; no cost or use restriction (not a Creative Commons licence) | holdout | sheets and ground truth |
| `lake_kegonsa_home` | Lake Kegonsa Home (OpeningDesign) | OpeningDesign, Lake Kegonsa Home (residential renovation project, GitHub) | CC BY-SA 4.0 | holdout | sheets and ground truth |
| `munich_terraced_house` | Neubau Reihenhaus mit Keller, Munich (terraced house) | ifc-bench dataset (Hugging Face), project city_house_munich: Neubau Reihenhaus mit Keller, Munich | CC BY 4.0 | holdout | sheets and ground truth |
| `kit_haus_g_h` | Haus G-H (KIT Karlsruhe) | opensourceBIM TestFiles (GitHub), AC9R1-Haus-G-H-Ver2-2x3.ifc, KIT Karlsruhe complete-buildings series | No per-file statement; hosting repository under GPL v3; KIT unrestricted-use statement not yet confirmed for this file | holdout | identifiers and script |
<!-- END HOLDOUT -->

## Independent set (`data/rendered_independent/`)

The sheets of this set were drawn by a second program (the SVG plan serializer of IfcOpenShell 0.8.5). None of its
sources states terms that cover derived drawings, so the set is released as identifiers and the regeneration script
`code/l5/scripts/render_independent.py`. The table is generated from `data/independent_sources.json`, which also gives
the URL and the citation of each model.

<!-- BEGIN INDEPENDENT -->
| Model | Name | Source | Terms as recorded | Role | Released as |
|---|---|---|---|---|---|
| `hitos_tromso` | HITOS, University of Tromso campus building (Statsbygg) | opensourceBIM TestFiles (HITOS_070308.ifc), copy in the ifc-bench dataset (projects/hitos/arc.ifc) | not stated (the hosting repository carries a GPL v3 file; the building belongs to Statsbygg; the original buildingSMART Norway terms are not available) | independent | identifiers and script |
| `fojab_landsarkivet` | Landsarkivet (Swedish regional archive), house D, FOJAB arkitekter | DURAARK data repository, BuildingData/03_IFC_E57/FOJAB_Landsarkivet_IFC.zip | not stated (repository: 'License varies'; no licence text found for this item) | independent | identifiers and script |
| `kit_niedriha` | NiedriHa house, KIT 'complete buildings' series | opensourceBIM TestFiles, AC90R1-niedriha-V2-2x3.ifc | not stated per file (hosting repository GPL v3; the KIT unrestricted-use statement covers FZK-Haus, not confirmed for this file) | independent | identifiers and script |
<!-- END INDEPENDENT -->

## Larger independent set (`data/rendered_independent_x2/`)

The second drawing program also drew this set, from 18 public IFC models that no other set of the study uses. The
repository holds the set in the form of the first independent set, as identifiers, checksums and the regeneration
scripts, for all 18 models. Fourteen models are student designs of the TUM GNI BIM Dataset under CC BY 4.0. For the
other four models, the terms of the individual file are not stated or could not be verified. The table is generated
from `data/independent_x2_d220_sources.json`, which also gives the citation of each model. Its last three rows are the
models that the data-quality rule of the set removes after the regeneration.

<!-- BEGIN LARGER -->
| Model | Name | Source | Terms as recorded | Role | Released as |
|---|---|---|---|---|---|
| `x2_bimserver_4351` | '4351', unidentified Revit 2011 architecture model (BIMserver test files) | '4351', unidentified Revit 2011 architecture model, BIMserver test files; copy in the ifc-bench dataset (projects/4351/arc.ifc) | not stated per file (opensourceBIM BIMserver test files, GPL v3 repository file) | independent, other source | identifiers and script |
| `x2_schultz_residence` | Schultz Residence (OpeningDesign) | OpeningDesign, Schultz Residence (GitHub) | MIT (LICENSE file of the repository; no separate terms for the model file) | independent, other source | identifiers and script |
| `x2_samuel_macalister` | Samuel Macalister sample house (Autodesk Revit basic sample project) | Samuel Macalister sample house (Autodesk Revit basic sample project), opensourceBIM TestFiles; copy in the ifc-bench dataset | not stated per file (Autodesk Revit sample project; GPL v3 repository file) | independent, other source | identifiers and script |
| `x2_gni2025_model_162` | TUM GNI BIM Dataset, 2025_BIMfundamentals, model_162 (student design) | TUM GNI BIM Dataset, 2025_BIMfundamentals | CC BY 4.0 (GNI BIM dataset LICENSE and README) | independent, course | identifiers and script |
| `x2_gni2025_model_10` | TUM GNI BIM Dataset, 2025_BIMfundamentals, model_10 (student design) | TUM GNI BIM Dataset, 2025_BIMfundamentals | CC BY 4.0 (GNI BIM dataset LICENSE and README) | independent, course | identifiers and script |
| `x2_gni2025_model_16` | TUM GNI BIM Dataset, 2025_BIMfundamentals, model_16 (student design) | TUM GNI BIM Dataset, 2025_BIMfundamentals | CC BY 4.0 (GNI BIM dataset LICENSE and README) | independent, course | identifiers and script |
| `x2_gni2025_model_175` | TUM GNI BIM Dataset, 2025_BIMfundamentals, model_175 (student design) | TUM GNI BIM Dataset, 2025_BIMfundamentals | CC BY 4.0 (GNI BIM dataset LICENSE and README) | independent, course | identifiers and script |
| `x2_gni2025_model_45` | TUM GNI BIM Dataset, 2025_BIMfundamentals, model_45 (student design) | TUM GNI BIM Dataset, 2025_BIMfundamentals | CC BY 4.0 (GNI BIM dataset LICENSE and README) | independent, course | identifiers and script |
| `x2_gni2025_model_128` | TUM GNI BIM Dataset, 2025_BIMfundamentals, model_128 (student design) | TUM GNI BIM Dataset, 2025_BIMfundamentals | CC BY 4.0 (GNI BIM dataset LICENSE and README) | independent, course | identifiers and script |
| `x2_gni2025_model_85` | TUM GNI BIM Dataset, 2025_BIMfundamentals, model_85 (student design) | TUM GNI BIM Dataset, 2025_BIMfundamentals | CC BY 4.0 (GNI BIM dataset LICENSE and README) | independent, course | identifiers and script |
| `x2_gni2025_model_147` | TUM GNI BIM Dataset, 2025_BIMfundamentals, model_147 (student design) | TUM GNI BIM Dataset, 2025_BIMfundamentals | CC BY 4.0 (GNI BIM dataset LICENSE and README) | independent, course | identifiers and script |
| `x2_gni2025_model_52` | TUM GNI BIM Dataset, 2025_BIMfundamentals, model_52 (student design) | TUM GNI BIM Dataset, 2025_BIMfundamentals | CC BY 4.0 (GNI BIM dataset LICENSE and README) | independent, course | identifiers and script |
| `x2_gni2025_model_140` | TUM GNI BIM Dataset, 2025_BIMfundamentals, model_140 (student design) | TUM GNI BIM Dataset, 2025_BIMfundamentals | CC BY 4.0 (GNI BIM dataset LICENSE and README) | independent, course | identifiers and script |
| `x2_gni2025_model_46` | TUM GNI BIM Dataset, 2025_BIMfundamentals, model_46 (student design) | TUM GNI BIM Dataset, 2025_BIMfundamentals | CC BY 4.0 (GNI BIM dataset LICENSE and README) | independent, course | identifiers and script |
| `x2_gni2025_model_123` | TUM GNI BIM Dataset, 2025_BIMfundamentals, model_123 (student design) | TUM GNI BIM Dataset, 2025_BIMfundamentals | CC BY 4.0 (GNI BIM dataset LICENSE and README) | independent, course | identifiers and script |
| `x2_gni2025_model_139` | TUM GNI BIM Dataset, 2025_BIMfundamentals, model_139 (student design) | TUM GNI BIM Dataset, 2025_BIMfundamentals | CC BY 4.0 (GNI BIM dataset LICENSE and README) | removed by the data-quality rule, course | identifiers and script |
| `x2_gni2025_model_3` | TUM GNI BIM Dataset, 2025_BIMfundamentals, model_3 (student design) | TUM GNI BIM Dataset, 2025_BIMfundamentals | CC BY 4.0 (GNI BIM dataset LICENSE and README) | removed by the data-quality rule, course | identifiers and script |
| `x2_nbs_lakeside` | NBS Lakeside Restaurant (NBS National BIM Library demonstration model) | NBS Lakeside Restaurant (NBS National BIM Library demonstration model), DURAARK data repository, BuildingData/01_IFC/NBS_Lakeside_ifc.zip | not stated (DURAARK data repository: 'License varies') | removed by the data-quality rule, other source | identifiers and script |
<!-- END LARGER -->

## What the terms mean for a reuse

- Models under CC BY 3.0 and CC BY 4.0. Reuse of the sheets and ground truth is allowed with attribution to the source
  named in the tables, a link to the licence, and a statement that the sheets are renderings of the model.
- Models under CC BY-SA 3.0 (`auckland_trapelo`) and CC BY-SA 4.0 (`lake_kegonsa_home`). Their sheets and ground-truth
  files are distributed under the same licence as the source, and a reuse must keep that licence.
- Models recorded as "Research use confirmed by the repository maintainers". The maintainers of the Auckland
  repository confirmed research use to the author. Reuse of these sheets is limited to research use with attribution.
  Anyone planning another use should ask the repository maintainers.
- The NIBS office building (`nibs_office_building`). The publisher's terms allow copying, distribution, display and
  derivation with citation of the source, as recorded in `data/holdout_sources.json`.
- Models whose record carries a note ("KIT statement presumed, not confirmed", "models provided as is", "original owner
  not stated"). The note is part of the recorded terms, and the models are provided without warranty.

## CubiCasa5K

The CubiCasa5K plans (Kalervo et al., 2019; Zenodo record 2613548; CC BY-NC-SA 4.0) are not redistributed in this
repository. Obtain the dataset from its publisher and follow its licence. The repository contains the lists of plan
identifiers, the run manifests and the score files that refer to them, and two files derived from the dataset:
`data/cubicasa_printed_labels.json` (a transcription of the room labels printed on the test plans) and
`data/cubicasa_room_name_map.json` (the map from printed names to the dataset's room classes). These two files are
shared under CC BY-NC-SA 4.0, the licence of the dataset.

## CVC-FP

The CVC-FP plans (de las Heras et al., 2015; CC BY-NC 4.0) are not redistributed. The repository contains the
converter of the CVC-FP SVG annotations to the scoring canvas (`code/l5/stage0_src/gt_raster_cvcfp.py`), the run
manifest and plan list, and the design groups used for clustered intervals (`data/external_cvcfp/design_groups.tsv`).

## Construction drawings from practice

The construction drawings of the check on drawings from practice belong to an industry partner and are not released.
## No warranty

The files are provided as is, without warranty of any kind. The terms above are those recorded when the models were
selected. Check the terms at the source before a reuse that is not research use.
