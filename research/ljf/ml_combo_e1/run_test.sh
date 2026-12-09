#!/usr/bin/env zsh
# E1 检验期：一条命令跑完（逐年重训 + 预测 + 解释 + 评价 + 作图 + 交叉核对）。
# 用法：./run_test.sh          检验期 2000–2025，只允许成功运行一次
#       ./run_test.sh pseudo   用同一份脚本在 1990–1999 演练（不读检验期标签）
set -u
PHASE=${1:-test}
unset DISPLAY WAYLAND_DISPLAY
export MPLBACKEND=Agg PYTHONIOENCODING=utf-8 PYTHONPATH=/path/to/quant_lab/class/analysis/ml_combo_e1
cd /path/to/quant_lab/class/analysis/ml_combo_e1 || exit 1
CPU=/path/to/quant_lab/envs/alpha_class/.venv/bin/python
GPU=/path/to/quant_lab/envs/alpha_class_gpu/.venv/bin/python
$CPU -c "import e1_common; e1_common.verify_freeze(); print('freeze ok')" || exit 1
if [ "$PHASE" = "test" ]; then
  if [ -e out/test/summary.csv ] || [ -e out/test/DONE_eval ]; then
    echo "检验期指标已生成，按协议不得重跑"; exit 1
  fi
  if [ -e out/test/STARTED ] && [ "${E1_CRASH_RERUN:-0}" != "1" ]; then
    echo "检验期曾启动但未产出指标；若是报错重跑，设 E1_CRASH_RERUN=1 并在报告中说明"; exit 1
  fi
  mkdir -p out/test
  date -Is >> out/test/STARTED
fi
mkdir -p out/$PHASE logs
if [ "${E1_EVAL_ONLY:-0}" != "1" ]; then
  $CPU fit_linear_gbm.py --phase $PHASE > logs/${PHASE}_cpu.log 2>&1 &
  P1=$!
  $GPU fit_nn.py --phase $PHASE > logs/${PHASE}_nn.log 2>&1 &
  P2=$!
  wait $P1; R1=$?
  wait $P2; R2=$?
  if [ $R1 -ne 0 ] || [ $R2 -ne 0 ]; then echo "拟合失败 cpu=$R1 nn=$R2"; exit 1; fi
fi
$CPU evaluate.py --phase $PHASE > logs/${PHASE}_eval.log 2>&1 || { echo "评价失败"; exit 1; }
$CPU crosscheck.py --phase $PHASE > logs/${PHASE}_crosscheck.log 2>&1 || echo "交叉核对失败（不影响主结果）"
echo "E1 $PHASE 完成 $(date -Is)"
