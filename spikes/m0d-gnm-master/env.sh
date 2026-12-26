S=spikes/m0d-gnm-master
W=workspace/m0d-gnm-master
P="$PWD/.venv/bin/python"
mkdir -p "$W/tmp/home"
export TMPDIR="$PWD/$W/tmp/" PYTHONPATH="$PWD/$S:$PWD:$PWD/spikes/m0-anatomy:$PWD/spikes/m0c-vertical-slice"
export THRUM_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
