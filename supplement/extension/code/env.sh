set -euo pipefail
W="$(cd "$(dirname "$0")" && pwd)"
cd "$W/../.."
P="$PWD"
export CUDA_VISIBLE_DEVICES="$1" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$P/tools/r16-python:$P/scripts/r18:$P/scripts"
shift
exec "$P/env/dpgs/bin/python" -u "$@"