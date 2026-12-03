#!/bin/zsh
# 2026-11-29: the r5 4B in the shipped 4B's own engine (Ollama safetensors nvfp4 pack from the train box), scored on
# the Mini (16 GB, the 4B tier's class) against the Mini's shipped-4B baseline (runs/base-grux-local_4b-local, 16384),
# so the laptop gains 0 GB and loads nothing. Tag grux-local:4b-r5mlx: displays "Grux Local", not a -v4 tag.
export PATH=/opt/homebrew/bin:$PATH
M=grux-local:4b-r5mlx; N=grux-local_4b-r5mlx; LOG=~/grux-eval/r5mlx4b.log; R=~/grux-eval/runs/$N-local
until mkdir ~/grux-eval/.evallock 2>/dev/null; do sleep 60; done
trap 'rmdir ~/grux-eval/.evallock' EXIT
while pgrep -f '[Pp]ython[0-9.]*( -[^ ]+)* +(eval_local|ab)\.py' > /dev/null; do sleep 60; done
echo "$(date) start $M" >> $LOG
ollama show $M --parameters > ~/grux-eval/params-$N.txt 2>&1; ollama show gruxai.com/grux/grux-local:4b --parameters > ~/grux-eval/params-shipped-4b.txt 2>&1
(cd ~/grux-eval/src-main/recipe && GRUX_SRC=$HOME/grux-eval/src/Grux GRUX_SRC_V3=$HOME/grux-eval/src-local/Grux331 \
   python3 eval_local.py --model $M --run $R --set local --num-ctx 16384 > $R.out 2>&1); rc=$?
echo "$(date) local 16384 rc=$rc rows=$(cat $R/*.jsonl 2>/dev/null | wc -l | tr -d ' ') $(ls $R/*.abort.json 2>/dev/null | head -1)" >> $LOG
(cd ~/grux-eval/fname-ab && NUM_CTX=16384 python3 ab.py $M > ~/grux-eval/fn16k-$N.txt 2>&1); rc=$?
echo "$(date) fn16k rc=$rc $(tail -1 ~/grux-eval/fn16k-$N.txt | head -c 120)" >> $LOG
curl -s -m 20 http://127.0.0.1:11434/api/generate -d "{\"model\":\"$M\",\"keep_alive\":0}" > /dev/null
echo "$(date) R5MLX4B-DONE" >> $LOG
