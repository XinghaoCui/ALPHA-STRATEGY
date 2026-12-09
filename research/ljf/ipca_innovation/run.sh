#!/usr/bin/env zsh
# 用法: ./run.sh script.py [args...]
cd "${0:A:h}"
unset DISPLAY WAYLAND_DISPLAY
export PYTHONIOENCODING=utf-8 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
exec /path/to/quant_lab/envs/alpha_class/.venv/bin/python "$@"
