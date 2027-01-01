# Source from this directory. Set W to an isolated work area and PY to the pinned interpreter.
set -eu -o pipefail
umask 077
export HERE=$PWD C2_BASE=$(cd ../.. && pwd) PRE=$PWD/../sonar08 Q=$PWD/../sonar095
export C25=$PWD/../c2_5_checkpoint_crossover C2_WORK=$W/fixture C2_OUT=$W/out
export OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 BLIS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 NUMBA_CACHE_DIR=$W/cache
export PYTHONPATH=$W/NSAD-C2:$C25/kit:$PRE:$Q
