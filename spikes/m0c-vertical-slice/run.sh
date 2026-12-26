#!/bin/sh
# Offline rebuild from the repository root, including the two reloaded sheets.
set -eu
S=spikes/m0c-vertical-slice
W=workspace/m0c-vertical-slice
P="$PWD/.venv/bin/python"
mkdir -p "$W/tmp"
export TMPDIR="$PWD/$W/tmp/" PYTHONPATH="$PWD/$S:$PWD:$PWD/spikes/m0-anatomy"
export THRUM_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for step in foundation cage atlas posefield wardrobe groom articulation materials master runtime file_audits readback deformation
do
    "$P" "$S/$step.py"
done
"$P" "$S/sheets.py" clay
"$P" "$S/sheets.py" dressed
# REPORT.md records the reviewed run. Regenerate its numeric appendix only
# after comparing both new sheets against the visual observations.
