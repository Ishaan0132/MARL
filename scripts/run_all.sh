#!/usr/bin/env bash
# Full experimental suite: pilot -> multi-seed benchmark -> Pareto sweep -> ablations.
set -e
cd "$(dirname "$0")/.."
python3 scripts/run_pilot.py
python3 scripts/run_benchmark.py
python3 scripts/run_pareto.py
python3 scripts/run_ablations.py
echo "All studies complete. See results/{pilot,benchmark,pareto,ablations}/"
