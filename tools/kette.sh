#!/bin/sh
# Trainingsläufe nacheinander (nie zwei zugleich). Aufruf im Ordner der Demo: PY=<Python mit torch> sh tools/kette.sh
export OMP_NUM_THREADS=1
PY="${PY:-python}"
for seed in 1 2; do
  echo "START azh $seed $(date +%T)"
  "$PY" -X utf8 -B tools/azh_train.py $seed 30000 2500,5000,10000,20000 < /dev/null
  echo "ENDE azh $seed rc=$? $(date +%T)"
done
echo "KETTE FERTIG $(date +%T)"
