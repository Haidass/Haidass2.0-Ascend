#!/bin/bash
set -uo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
IMAGE=tile-acc-910:cann9.2.0-beta.2
POLL_SECONDS=${POLL_SECONDS:-15}
MAX_WAIT_SECONDS=${MAX_WAIT_SECONDS:-3600}
MODEL=/mnt/data1/mzy/haidass2_chat_20261213

exec 9>/tmp/haidass_ascendc_pr2_waiter.lock
if ! flock -n 9; then
    echo "another PR2 waiter is active"
    exit 1
fi

idle_die() {
    npu-smi info | awk -F'|' '
        BEGIN { for (die = 0; die < 8; ++die) busy[die] = 0 }
        {
            device = $2
            gsub(/^[[:space:]]+|[[:space:]]+$/, "", device)
            process = $3
            gsub(/^[[:space:]]+|[[:space:]]+$/, "", process)
            if (device ~ /^[0-9]+[[:space:]]+[01]$/ && process ~ /^[0-9]+$/) {
                split(device, fields, /[[:space:]]+/)
                die = fields[2] + 0
                if (die >= 0 && die < 8) busy[die] = 1
            }
        }
        END {
            for (die = 0; die < 8; ++die) {
                if (!busy[die]) {
                    print die
                    exit
                }
            }
        }
    '
}

echo "waiter_pid=$$ started=$(date --iso-8601=seconds) poll_seconds=$POLL_SECONDS"
while (( SECONDS < MAX_WAIT_SECONDS )); do
    die=$(idle_die)
    if [[ -n "$die" ]]; then
        echo "selected_physical_die=$die detected=$(date --iso-8601=seconds)"
        docker run --rm --name "haidass-ascendc-pr2-die${die}-$$" \
            --device "/dev/davinci${die}" \
            --device /dev/davinci_manager \
            --device /dev/devmm_svm \
            --device /dev/hisi_hdc \
            -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
            -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
            -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
            -v /usr/local/dcmi:/usr/local/dcmi:ro \
            -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
            -v "$ROOT:/workspace" \
            -v "$MODEL:/job:ro" \
            -e PYTHONDONTWRITEBYTECODE=1 \
            -e PYTHONWARNINGS=ignore \
            -e "HAIDASS_PHYSICAL_DIE=$die" \
            -w /workspace "$IMAGE" bash -lc '
                source /usr/local/Ascend/cann-9.2.0-beta.2/bin/setenv.bash >/dev/null 2>&1
                export PYTHONPATH=/job/src:/job:${PYTHONPATH:-}
                /opt/venvs/training/bin/python -m haidass_ascend.bench.bench_ascendc \
                    --device npu:0 --checkpoint /job/base --report docs/haidass/ascendc_pr1_bench.json &&
                /opt/venvs/training/bin/python -m haidass_ascend.bench.bench_train_kernel \
                    --device npu:0 --report docs/haidass/ascendc_pr2_train_bench.json
            '
        status=$?
        echo "benchmarks_exit=$status finished=$(date --iso-8601=seconds) physical_die=$die"
        exit "$status"
    fi
    sleep "$POLL_SECONDS"
done

echo "wait_timeout_seconds=$MAX_WAIT_SECONDS finished=$(date --iso-8601=seconds)"
exit 124
