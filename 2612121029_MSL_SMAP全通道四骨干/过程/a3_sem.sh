#!/bin/bash
# A3 补位跑：逐行启动，保持本卡上 run1 总数（含其他 runner 的）不超过 MAX；跳过 rc=0 的任务。
J=$1; MAX=${2:-8}; L=/data/TSA/benchmark/logs/a3; mkdir -p $L
run1() { IFS=$'\t' read -r n c cmd <<< "$1"; [ -f $L/$n.rc ] && [ "$(cat $L/$n.rc)" = 0 ] && exit 0
  cd "$c" && CUDA_VISIBLE_DEVICES=0 bash -c "$cmd" > $L/$n.log 2>&1; echo $? > $L/$n.rc; }
export -f run1; export L
while IFS= read -r line; do
  [ -z "$line" ] || [ "${line:0:1}" = "#" ] && continue
  while [ "$(pgrep -c -f '^bash -c run1')" -ge "$MAX" ]; do sleep 30; done
  bash -c 'run1 "$@"' _ "$line" &
  sleep 20
done < "$J"
wait; echo ALLDONE > $L/$(basename $J).done
