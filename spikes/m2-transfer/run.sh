#!/bin/sh
# From repository root. Start a fresh run in an empty output tree.
set -eu
. spikes/m2-transfer/env.sh
"$P" "$S/freeze.py"
build_one() {
    "$P" "$S/build_character.py" "$1" extract face preflight wardrobe groom detail materials master runtime readback
    "$P" "$S/build_character.py" "$1" deformation &
    sweep=$!
    rc=0
    "$P" "$S/build_character.py" "$1" audit lod render || rc=1
    wait "$sweep" || rc=1
    return "$rc"
}
if [ "$#" -gt 0 ]; then
    build_one "$1"
    exit
fi
(build_one ivar && build_one wardrobe_swap) &
a=$!
(build_one arun && build_one mara) &
b=$!
rc=0
wait "$a" || rc=1
wait "$b" || rc=1
"$P" "$S/sheet.py"
"$P" "$S/check_cast.py"
exit "$rc"
