#!/bin/sh
# From the repository root, offline. Existing M0-C assets and code are read-only.
set -eu
. spikes/m0d-gnm-master/env.sh
for step in foundation posefield reach face
do
    "$P" "$S/$step.py" > "$W/tmp/$step.log" 2>&1
done
sh "$S/export.sh"
sh "$S/verify.sh" &
gates=$!
"$P" "$S/sheets.py" clay > "$W/tmp/clay.log" 2>&1
"$P" "$S/compare.py" > "$W/tmp/compare.log" 2>&1
"$P" "$S/sheets.py" dressed > "$W/tmp/dressed.log" 2>&1
wait "$gates"
"$P" "$S/contract.py"
# REPORT.md records a specific reviewed run. Do not copy its visual verdict onto a rebuild.
