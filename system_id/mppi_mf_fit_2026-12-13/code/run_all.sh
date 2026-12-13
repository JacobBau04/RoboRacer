#!/bin/bash
# Fit the MPPI 'st_mf' (Magic Formula) tyres on all 2026-12-06 race3_final driving (race day, practice + the race).
# Data: ../data/<run>/raw.npz = every 2026-12-06 GPU-copy run's raw.npz, plus those bag_to_raw.py made for the runs
# that had only a bag (the race 19-07-41, 16-43-42, 18-20-05, 14-38-36, 11-42-34).
#   dropped: 11-50-15 (NODE_DELAY_YAW_K 0.025 weave, the car slid: as in the 12-06 st refit),
#            12-48-42 (orphan recorder: 41 min that duplicate 12-49-01 .. 13-29-28; 2 s unique)
#   12-08-03 61-77 s dropped (wall hit, pinned). Impacts / pins / launches / /drive gaps / joystick: automatic.
# Load safety (the Jetson is the car computer): jobs run only while the car stack is DOWN, at nice 19, at most 2 at a
# time, SIGSTOPped while mppi_node / particle_filter / the run recorder runs. Log: ../results/guard.log
cd "$(dirname "$0")"
R=../results
mkdir -p $R
live() { pgrep -f '^[^ ]*python[^ ]* .*(__node:=mppi_node|__node:=particle_filter |run_recorder_real)' >/dev/null; }
log() { echo "$(date +%T) $*" >> $R/guard.log; }
D=$HOME/f1tenth_gpu_ws/src/RoboRacer_B_est/mppi/data
C="--exclude-window 2026-12-06_12-08-03:61-77"

batch() {   # batch "<name> <args>" ... : run the given jobs in parallel, paused while the car stack is up
  while live; do sleep 5; done
  local PIDS="" job name
  for job in "$@"; do
    name=${job%% *}
    nice -n 19 python3 tyre_fit_mf.py $RUNS $C ${job#* } --json $R/$name.json > $R/$name.txt 2>&1 &
    PIDS="$PIDS $!"
  done
  log "started$PIDS: $*"
  local stopped=0
  while [ -n "$(for p in $PIDS; do kill -0 $p 2>/dev/null && echo y; done)" ]; do
    if live; then [ $stopped = 0 ] && { kill -STOP $PIDS 2>/dev/null; stopped=1; log "car stack up: paused"; }
    else [ $stopped = 1 ] && { kill -CONT $PIDS 2>/dev/null; stopped=0; log "car stack down: resumed"; }; fi
    sleep 1
  done
  log "batch done"
}

log "run_all start"
RUNS=$( (for x in ../data/2026-12-06_*; do [ -f $x/raw.npz ] && echo $(cd $x && pwd); done
         ) \
       | grep -v -e 2026-12-06_11-50-15 -e 2026-12-06_12-48-42)
echo "$RUNS" > $R/runs_used.txt
batch "fit_steady_h1 --start steady --loro --pair --grip --png $R/fit_steady_h1.png" \
      "fit_gyro_h1 --start gyro --loro --pair --grip --png $R/fit_gyro_h1.png"
batch "fit_steady_h2 --start steady --horizon 2.0 --every 0.2" \
      "fit_gyro_h2 --start gyro --horizon 2.0 --every 0.2"
log "run_all done"
