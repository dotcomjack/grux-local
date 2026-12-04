#!/bin/zsh
# 2026-11-28 Gate 1 wave: shipped 4B and 9B on the Grux 3.3.1 local turn at their tier windows (4B: 16 GB Macs,
# 16384; 9B: 24 GB and up, 32768), file naming at the same windows, then v1, v2, s1 one pass each.
export PATH=/opt/homebrew/bin:$PATH
L=~/grux-eval/run-base49.log; echo "$(date) start" >> $L
E="GRUX_SRC=$HOME/grux-eval/src/Grux GRUX_SRC_V3=$HOME/grux-eval/src-local/Grux331"
for spec in "grux-local:4b 16384" "grux-local:9b 32768"; do
  M=${spec% *}; C=${spec#* }; N=${M//[:\/]/_}
  (cd ~/grux-eval/src-main/recipe && env GRUX_SRC=$HOME/grux-eval/src/Grux GRUX_SRC_V3=$HOME/grux-eval/src-local/Grux331 python3 eval_local.py --model $M --run ~/grux-eval/runs/base-$N-local --set local --num-ctx $C > ~/grux-eval/runs/base-$N-local.out 2>&1); echo "$(date) $M local $C rc=$?" >> $L
  (cd ~/grux-eval/fname-ab && NUM_CTX=$C python3 ab.py $M > fn-$N-$C.txt 2>&1); echo "$(date) $M fn $C rc=$?" >> $L
done
for spec in "grux-local:4b 16384" "grux-local:9b 32768"; do
  M=${spec% *}; C=${spec#* }; N=${M//[:\/]/_}
  for s in holdout holdout2 s1; do
    (cd ~/grux-eval/src-main/recipe && env GRUX_SRC=$HOME/grux-eval/src/Grux GRUX_SRC_V3=$HOME/grux-eval/src-local/Grux331 python3 eval_local.py --model $M --run ~/grux-eval/runs/base-$N-$s --set $s --num-ctx 16384 > ~/grux-eval/runs/base-$N-$s.out 2>&1); echo "$(date) $M $s rc=$?" >> $L
  done
done
echo BASE49-ALLDONE >> $L
