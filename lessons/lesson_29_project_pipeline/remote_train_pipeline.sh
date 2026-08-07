#!/usr/bin/env bash

set -uo pipefail

ISAACLAB_ROOT=/root/IsaacLab
DATA_ROOT=/root/gpufree-data
G1_PID_FILE="$DATA_ROOT/project_29_g1_rough/train.pid"
PIPELINE_LOG="$DATA_ROOT/project_pipeline.log"

log() {
    printf '%s %s\n' "$(date '+%F %T')" "$*" | tee -a "$PIPELINE_LOG"
}

run_task() {
    local project_dir="$1"
    local task_name="$2"
    local num_envs="$3"
    local seed="$4"

    mkdir -p "$project_dir"
    log "START task=$task_name envs=$num_envs seed=$seed dir=$project_dir"
    (
        cd "$project_dir" || exit 1
        TERM=xterm-256color "$ISAACLAB_ROOT/isaaclab.sh" -p \
            "$ISAACLAB_ROOT/scripts/reinforcement_learning/rsl_rl/train.py" \
            --task "$task_name" \
            --num_envs "$num_envs" \
            --seed "$seed" \
            --headless \
            > train.log 2>&1
    )
    local exit_code=$?
    printf '%s\n' "$exit_code" > "$project_dir/train.exit"
    log "END task=$task_name exit=$exit_code"
}

if [[ -f "$G1_PID_FILE" ]]; then
    g1_pid="$(<"$G1_PID_FILE")"
    log "WAIT project_29_g1_rough pid=$g1_pid"
    while kill -0 "$g1_pid" 2>/dev/null; do
        sleep 30
    done
fi

run_task \
    "$DATA_ROOT/project_30_go2_rough" \
    "Isaac-Velocity-Rough-Unitree-Go2-v0" \
    4096 \
    43

run_task \
    "$DATA_ROOT/project_31_franka_lift" \
    "Isaac-Lift-Cube-Franka-v0" \
    4096 \
    44

run_task \
    "$DATA_ROOT/project_31_franka_drawer" \
    "Isaac-Open-Drawer-Franka-v0" \
    4096 \
    45

log "ALL TRAINING TASKS COMPLETE"
