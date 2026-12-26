#!/bin/sh
# Rebuild from the repository root with the archived M0-D response fields and Mara inputs.
set -eu
. spikes/m1-hero/env.sh
"$P" "$S/extract.py" > "$W/tmp/extract.log" 2>&1
sh "$S/build.sh"
sh "$S/verify.sh" &
gates=$!
"$P" "$S/edit.py" > "$W/tmp/edit.log" 2>&1 &
edit=$!
"$P" "$S/lighting.py" M0D pair > "$W/tmp/old.log" 2>&1
"$P" "$S/lighting.py" M1 pair overcast midday_sun raking dim_warm > "$W/tmp/lighting.log" 2>&1
"$P" "$S/inspection.py" > "$W/tmp/inspection.log" 2>&1
"$P" "$S/sheets.py"
wait "$edit"
wait "$gates"
"$P" "$S/receipts.py"
"$P" "$S/features.py"
"$P" "$S/measure.py"
