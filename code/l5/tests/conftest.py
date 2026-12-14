"""Test configuration: the package root on sys.path; tests run from the repository root, where the released files
store their paths; a few tests that need a script or stored data outside this repository are skipped with the reason."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT.parents[1])

_SKIP = {
    "test_fit.py::test_fit_summary_pairs_pooled_ratios_with_a_shared_cluster_draw": "needs an analysis script of the study",
    "test_fit.py::test_fit_run_refuses_an_existing_run_and_fit_dev_refuses_test_sheets": "needs the run scripts of the study",
    "test_scale_estimate.py::test_quantity_rescale_reproduces_delivered_and_true_columns": "needs an analysis script of the study",
    "test_scalebar_variant.py": "needs the script that drew the scale-bar variant of the drawings",
    "test_verify.py::test_pilot10_walls_within_005_of_k3": "needs the stored records of the pilot run",
    "test_verify.py::test_pilot10_other_classes_reproduce_k3": "needs the stored records of the pilot run",
    "test_independent_set.py::test_manifest_columns_and_rows": "needs the drawings of the independent set (regenerated, not shipped)",
    "test_independent_set.py::test_index_consistency_and_folder_check": "needs the drawings of the independent set (regenerated, not shipped)",
    "test_finetune.py::test_config_diff_allow_report_and_argv": "needs a configuration check script of the study",
    "test_finetune.py::test_config_diff_drops_the_decoding_flag": "needs a configuration check script of the study",
    "test_finetune.py::test_eval_config_resolution_writes_nothing": "needs a configuration check script of the study",
    "test_finetune.py::test_coord_frame_check": "needs a check script of the study",
    "test_finetune.py::test_mix_disjointness_checks": "needs the builder of a mixed training set of the study",
    "test_finetune.py::test_mix_forbidden_sources_are_read": "needs the builder of a mixed training set of the study",
    "test_finetune.py::test_chain_decoding_variable_wins_over_file": "needs the run scripts of the study",
    "test_finetune.py::test_chain_decoding_from_file": "needs the run scripts of the study",
    "test_finetune.py::test_chain_decoding_neither_is_the_stored_sampling": "needs the run scripts of the study",
}


def pytest_collection_modifyitems(config, items):
    for item in items:
        name = item.nodeid.split("/")[-1]
        reason = _SKIP.get(name) or _SKIP.get(name.split("[")[0]) or _SKIP.get(name.split("::")[0])
        if reason:
            item.add_marker(pytest.mark.skip(reason=reason))
