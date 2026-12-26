set -eu
. spikes/m1-hero/env.sh
for i in face wardrobe groom detail materials master runtime; do
    "$P" "$S/$i.py" > "$W/tmp/$i.log" 2>&1 || { tail -30 "$W/tmp/$i.log"; exit 1; }
done
