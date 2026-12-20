#!/usr/bin/env bash
# Run the full pipeline, one log file per step.
#   bash run_all.sh           full run (2 to 3 hours on 16 cores, GPU recommended)
#   bash run_all.sh --quick   smoke test (a few minutes)
set -e
cd "$(dirname "$0")/src"
mkdir -p ../results/logs
OPT="$1"
STEPS="step0_download step1a_unodc_panel step1_panel step2_calibration step2b_mcmc step2c_properties step3_training \
step4_naive_evaluation step5_figures diagrams step6_tables step4b_evaluation step4c_criteria \
step6b_evaluation_outputs step6c_criteria_outputs"
for s in $STEPS; do
  echo "[$(date '+%F %T')] start $s" | tee -a ../results/logs/pipeline.log
  python -u "$s.py" $OPT > "../results/logs/$s.log" 2>&1 \
    || { echo "FAILED $s (see results/logs/$s.log)" | tee -a ../results/logs/pipeline.log; exit 1; }
  echo "[$(date '+%F %T')] end   $s" | tee -a ../results/logs/pipeline.log
done
echo "Pipeline finished" | tee -a ../results/logs/pipeline.log
