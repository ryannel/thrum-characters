#!/bin/sh
set -eu
. spikes/m0d-gnm-master/env.sh
for step in wardrobe groom detail materials master runtime
do
    "$P" "$S/$step.py" > "$W/tmp/$step.log" 2>&1
done
