#!/usr/bin/env bash
# The ablations of DGWM (paper, ablation table), each a full arm built from the stored IRs of the 462 rendered test
# drawings with the flags of the full method (--fit --scale-estimate) and one change. Run from code/l5:
#   bash scripts/ablations/run_ablations.sh <source run> [<runs root>]
# <source run>: a run folder under the runs root with state/<plan_id>/refine2.json (the interpreter's IRs of the test
# drawings, the output of `cli.py run`). Every arm is written to <runs root>/abl_<name> and scored
# with scripts/score_run.py at the true scale into results/abl_<name>.
#   full        the method as published (reference arm)
#   sigma0      no stroke subtraction: the drawn band is taken as the thickness   (environment L5_ABLATION=sigma0)
#   mean        mean instead of median over the stations                          (L5_ABLATION=mean)
#   nogate      no validity gates (station count, band ratio, plausibility)       (L5_ABLATION=nogate)
#   nopool      no pooling over the collinear runs the build joins: guard pool_runs false (nopool.json) and the fit
#               without its pool step (fit steps recentre,thickness)
#   nodead      no dead band: min_change_px 0 instead of 1.5 px                    (nodead.json)
#   metricdead  a dead band of 10 mm in the building instead of 1.5 px: 1.18, 0.59 and 0.39 px at 1:100, 1:200 and
#               1:300 (metricdead_<scale>.json, each scale on its own drawings)
#   norefit     the fit without its thickness step                                 (fit steps recentre,pool)
set -euo pipefail
SRC=${1:?source run}; R=${2:-../../runs}
HERE=$(cd "$(dirname "$0")" && pwd)
M=../../data/manifest_r2_full462.tsv
pfs() { name=$1; shift; python -B cli.py pipeline-from-state --source-run "$SRC" --source-state refine2 --manifest "$M" \
          --run "abl_$name" --mode drafting --stages guard,build --fit --scale-estimate --runs-root "$R" "$@"; }
score() { python -B scripts/score_run.py --run "abl_$1" --manifest "${2:-$M}" --states guarded --runs-root "$R" \
            --out "../../results/abl_$1"; }
pfs full;                                                                   score full
L5_ABLATION=sigma0 pfs sigma0;                                              score sigma0
L5_ABLATION=mean   pfs mean;                                                score mean
L5_ABLATION=nogate pfs nogate;                                              score nogate
pfs nopool --fit-steps recentre,thickness --param-overrides "$HERE/nopool.json"; score nopool
pfs nodead --param-overrides "$HERE/nodead.json";                            score nodead
pfs norefit --fit-steps recentre,pool;                                       score norefit
for s in 100 200 300; do                                   # the 10 mm dead band in sheet px differs per scale
  L=$(mktemp); awk -F'\t' -v s=$s 'NR > 1 && $4 == s {print $1}' "$M" > "$L"
  pfs "metricdead_$s" --plans "$L" --param-overrides "$HERE/metricdead_$s.json"
  ML=$(mktemp); head -1 "$M" > "$ML"; awk -F'\t' -v s=$s 'NR > 1 && $4 == s' "$M" >> "$ML"
  score "metricdead_$s" "$ML"; rm -f "$L" "$ML"
done
