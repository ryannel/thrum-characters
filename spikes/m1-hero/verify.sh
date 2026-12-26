set -eu
. spikes/m1-hero/env.sh
"$P" "$S/audit.py" > "$W/tmp/audit.log" 2>&1 &
job=$!
"$P" "$S/readback.py" > "$W/tmp/readback.log" 2>&1
"$P" "$S/deformation.py" > "$W/tmp/deformation.log" 2>&1
wait "$job"
