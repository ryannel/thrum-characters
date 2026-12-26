S=spikes/m2-transfer
W=workspace/m2-full
P="$PWD/.venv/bin/python"
mkdir -p "$W/tmp/home"
export TMPDIR="$PWD/$W/tmp/" PYTHONPATH="$PWD/$S:$PWD:$PWD/spikes/m0d-gnm-master:$PWD/spikes/m0-anatomy:$PWD/spikes/m0c-vertical-slice"
export THRUM_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HOME="$PWD/$W/tmp/home" XDG_CACHE_HOME="$PWD/$W/tmp/cache"
