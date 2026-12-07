#!/bin/bash
# usage: run.sh NAME SEED D ARGS...
n=$1; s=$2; D=$3; shift 3
cd "$(dirname "$0")"; mkdir -p tele_runs
OMP_NUM_THREADS=1 python3 noise_toy.py --tag spike --cost 0.03 --ro 1.0 --trials 20000 --block 4000 --noise 0.05 --npop 10 --D $D --seed $s "$@" > tele_runs/${n}_D${D}_s$s.txt 2>&1
