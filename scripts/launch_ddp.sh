#!/bin/bash
source "$(dirname "$0")/common.sh"
n=$1; mode=$2;shift 2
case "$mode-$n" in parity-1|bench-8|bench-16|train-8|train-16) ;; *) exit 2;; esac
job=$mode-$n
if [ "$mode" = train ];then
 job=${TRAIN_JOB:-v2-sft0}
 case "$job" in v2-sft0|v2-sft0-lr8e5|v2-sft0-lr8e5-ngunfreeze) ;; *) exit 2;; esac
 test ! -e "runs/$job/started"
 python3 -c 'import json,sys
m=json.load(open("data/en_sft0/manifest.json"))
assert m["language"]=="en" and 150000000<=m["stats"]["tokens"]<=300000000
assert json.load(open("docs/parity.json"))["passed"]
assert any(r["dies"]==int(sys.argv[1]) and r["tokens_per_second"]>0 and r["aicore_samples"]>0 for r in json.load(open("docs/train_bench.json"))["benchmarks"])' "$n"
fi
devices $(seq 0 $((n-1)))
docker run "${flags[@]}" -v "$OLD:/job:ro" -e NPROC="$n" -e JOB="$job" -e HCCL_IF_BASE_PORT=48000 7aba23deaf61 -c '
 exec > "logs/$JOB.log" 2>&1
 for f in /usr/local/Ascend/{cann/ascend-toolkit,ascend-toolkit,cann}/set_env.sh;do if test -f "$f";then source "$f";break;fi;done
 export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:$LD_LIBRARY_PATH
 export PYTHONPATH=/job/src:/job:$PYTHONPATH
 if test "$NPROC" = 1;then
 python3 -u scripts/train_ddp.py "$@"
 else
 python3 -u -m torch.distributed.run --nnodes 1 --nproc-per-node "$NPROC" --master-addr 127.0.0.1 --master-port 29846 scripts/train_ddp.py "$@"
 fi
 rc=$?;echo "$rc" > "runs/$JOB/exit";exit "$rc"' sh "$mode" "$@"

if [ "$mode" = bench ];then
  nohup python3 -u scripts/monitor.py "$n" > "logs/aicore-$n.log" 2>&1 </dev/null &
  echo "monitor pid $!"
fi
