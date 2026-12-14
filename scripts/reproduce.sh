#!/usr/bin/env bash
set -eu

export PYTHONPATH=src
export MPLBACKEND="${MPLBACKEND:-Agg}"
export LOKY_MAX_CPU_COUNT="${LOKY_MAX_CPU_COUNT:-1}"

python -m quiminformatica.audit --data-only
for stage in curation descriptors chemical_space modeling interpretability tutorial_alignment population_sensitivity
do
    python -m "quiminformatica.$stage"
done
