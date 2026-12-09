#!/usr/bin/env zsh
# E2：一条命令跑完（逐年重训 + 组合 + 成本 + 评价）。
# 用法：./run_e2.sh pseudo   1990–1999 演练（只用 E1 dev 标签）
#       ./run_e2.sh test     2000–2025，只允许启动一次
set -u
PHASE=${1:-test}
unset DISPLAY WAYLAND_DISPLAY
export MPLBACKEND=Agg PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1
cd /path/to/quant_lab/class/analysis/ml_combo_e2 || exit 1
PY=/path/to/quant_lab/envs/alpha_class/.venv/bin/python
if [ "$PHASE" = "test" ]; then
  $PY -c "import e2_common; e2_common.verify_freeze_e2(); print('E2 freeze ok')" || exit 1
  if [ -e out/test/summary.csv ] || [ -e out/test/DONE_eval ]; then
    echo "检验期指标已生成，按协议不得重跑"; exit 1
  fi
  if [ -e out/test/STARTED ] && [ "${E2_CRASH_RERUN:-0}" != "1" ]; then
    echo "检验期曾启动但未产出指标；若是报错重跑，设 E2_CRASH_RERUN=1 并在 README 说明"; exit 1
  fi
  mkdir -p out/test
  date -Is >> out/test/STARTED
fi
mkdir -p out/$PHASE logs
if [ "${E2_EVAL_ONLY:-0}" != "1" ]; then
  $PY fit_e2.py --phase $PHASE > logs/${PHASE}_fit.log 2>&1 || { echo "拟合失败"; exit 1; }
fi
$PY evaluate_e2.py --phase $PHASE > logs/${PHASE}_eval.log 2>&1 || { echo "评价失败"; exit 1; }
echo "E2 $PHASE 完成 $(date -Is)"
