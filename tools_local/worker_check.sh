#!/bin/bash
# The only command the opencode worker may run: compile the package and run the CPU test suite.
cd "$(dirname "$0")/.." || exit 1
export CUDA_VISIBLE_DEVICES=""
"$HOME/venv/bin/python" -m compileall -q fusion tests notebooks/nb_cells_a.py notebooks/nb_cells_b.py && echo COMPILE_OK
"$HOME/venv/bin/python" -m pytest -q -p no:anyio tests 2>&1 | tail -25
