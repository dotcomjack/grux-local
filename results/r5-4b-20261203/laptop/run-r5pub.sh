#!/bin/zsh
# 2026-12-03: r5 4B card rows the Mini could not finish (every 16384 run there aborted on memory pressure since its
# reboot: 3.2M pages swapped out with 1 GB of swap; cause NOT PROVEN). This MacBook Pro (M4 Pro, 48 GB, Ollama
# 0.40.19) scores the publish bytes grux-local:4b-r5pub (5482e054) beside the current :4b (grux-local:4b-shipped,
# 1de64723) on s1, held-out v1 and held-out v2 at 16384, with the Mini's own scorer copy (src-main, eval_local.py
# 123260a9, local_turn.py dadeb5b5) and its Grux source copies. Pass counts only: speed here is not a card number.
N=~/Code/AI/grux-local/results/laptop-eval-20261203; O=~/Code/AI/grux-local/results/laptop-eval-20261128
LOG=$N/run-r5pub.log; export GRUX_SRC=$O/src/Grux GRUX_SRC_V3=$O/src-local/Grux331
lg() { echo "$(date) $*" >> $LOG; }
until mkdir $O/.lock 2>/dev/null; do sleep 60; done
trap 'rmdir $O/.lock' EXIT
while pgrep -f '[Pp]ython[0-9.]*( -[^ ]+)* +(eval_local|ab)\.py' > /dev/null; do sleep 60; done
lg "start $(ollama --version 2>&1 | tail -1)"
for t in "grux-local:4b-r5pub 5482e054b1c8" "grux-local:4b-shipped 1de6472396f2"; do
  d=$(ollama list | awk -v m=${t% *} '$1==m{print $2}'); [ "$d" = "${t#* }" ] || { lg "STOP: ${t% *} is $d, not ${t#* }"; exit 3; }
done
lg "digests ok; memory: $(memory_pressure | tail -1)"
unload() { curl -s localhost:11434/api/generate -d "{\"model\":\"$1\",\"keep_alive\":0}" > /dev/null; sleep 3; }
for s in s1 holdout holdout2; do
  for M in grux-local:4b-r5pub grux-local:4b-shipped; do
    free=$(df -k / | tail -1 | awk '{print int($4/1048576)}'); [ $free -lt 20 ] && { lg "STOP: $free GB free, under the 20 GB floor"; exit 4; }
    n=${M//[:\/]/_}-$s; a=(); [ $s != s1 ] && a=(--set $s)
    (cd $N/src-main/recipe && caffeinate -i python3 eval_local.py --model $M --num-ctx 16384 --run $N/runs/$n $a > $N/runs/$n.out 2>&1); rc=$?
    unload $M
    lg "$n rc=$rc rows=$(cat $N/runs/$n/*.jsonl 2>/dev/null | wc -l | tr -d ' ') $(ls $N/runs/$n/*.abort.json 2>/dev/null | head -1) mem: $(memory_pressure | tail -1 | awk '{print $NF}')"
  done
done
lg R5PUB-LAPTOP-DONE
