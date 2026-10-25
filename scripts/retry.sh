#!/bin/bash
# usage: retry.sh <tries> <logfile> <cmd...> ; reruns a resumable job until it exits 0 (GPU is shared; OOM crashes are expected)
n=$1; log=$2; shift 2
for i in $(seq 1 $n); do "$@" >> "$log" 2>&1 && exit 0; echo "retry $i $(date)" >> "$log"; sleep 90; done; exit 1
