ARC_REPO="${ARC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"   # repository root
export GR00T_WBC_DIR="${GR00T_WBC_DIR:?set GR00T_WBC_DIR to the GR00T-WholeBodyControl checkout}" GSIM_SELFCOL=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${ARC_PY:-python3}
cd $ARC_REPO/standup/scripted
