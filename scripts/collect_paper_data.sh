#!/usr/bin/env bash
# collect_paper_data.sh -- copy the files the UT27 paper's numbers come from
# into ~/perch-hoplite/paper/data, and export the orca_v4 training set.
# Copies only; deletes nothing; never overwrites an existing file.
# Run on spark-ae0e from ~/perch-hoplite with the venv active:
#   bash scripts/collect_paper_data.sh 2>&1 | tee ~/collect_paper_data.log

PH=/mnt/PAM_Analysis/perch-hoplite
OUT=paper/data
mkdir -p "$OUT"

FILES=(
  "$PH/results/MARS_20180401_20180430_v4_orcaval.csv"
  "$PH/results/MARS_20180401_20180430_v10_orcaval.csv"
  "$PH/results/MARS_20180501_20180531_v4_orcaval.csv"
  "$PH/results/MARS_20180501_20180531_v10_orcaval.csv"
  "$PH/results/MARS_20201001_20201031_v4_orcaval.csv"
  "$PH/results/MARS_20201001_20201031_v10_orcaval.csv"
  "$PH/results/MARS_20260401_20260430_v4_orcaval.csv"
  "$PH/results/MARS_20260401_20260430_v10_orcaval.csv"
  "$PH/models/orca_v4.metrics.json"
  "$PH/models/orca_v10.metrics.json"
  "$PH/json_labels/labels_2018_04_orca_call.json"
  "$PH/json_labels/labels_2018_05_orca_call.json"
)

echo "== copying files into $OUT =="
for f in "${FILES[@]}"; do
  dest="$OUT/$(basename "$f")"
  if [ ! -e "$f" ]; then
    echo "MISSING  $f"
  elif [ -e "$dest" ]; then
    echo "EXISTS   $dest (not overwritten)"
  else
    cp "$f" "$dest"
    echo "COPIED   $f"
  fi
done

echo
echo "== exporting the orca_v4 training set =="
V4DB="$PH/db/MARS_combined_3month_32kHz_norm_v2"
if [ -d "$V4DB" ]; then
  python3 tools/export_tsne_data.py --db-dir "$V4DB" --output "$OUT/tsne_v4_training_labels.npz"
else
  echo "MISSING  $V4DB"
fi

echo
echo "== if any file is MISSING, list what is there =="
ls "$PH/results" | grep -E "MARS_2018040|MARS_2018050|MARS_2020100|MARS_2026040"
ls "$PH/models" | grep -E "orca_v4|orca_v10"
ls "$PH/json_labels" | grep -E "2018_0[45]"

echo
ls -l "$OUT"
