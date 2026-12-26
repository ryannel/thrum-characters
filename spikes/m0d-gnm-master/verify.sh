#!/bin/sh
set -eu
. spikes/m0d-gnm-master/env.sh
"$P" "$S/file_audits.py" > "$W/tmp/files.log" 2>&1 &
audit=$!
"$P" "$S/readback.py" > "$W/tmp/import.log" 2>&1
"$P" "$S/deformation.py" > "$W/tmp/deformation.log" 2>&1
wait "$audit"
