#!/usr/bin/env bash

set -uo pipefail

ISAACLAB_ROOT=/root/IsaacLab
DATA_ROOT=/root/gpufree-data
MAIN_PIPELINE_PID_FILE="$DATA_ROOT/pipeline.pid"
PROJECT_DIR="$DATA_ROOT/project_32_go2_fast_flat_v2"
LOG="$DATA_ROOT/project_extended_pipeline.log"

log() {
    printf '%s %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG"
}

if [[ -f "$MAIN_PIPELINE_PID_FILE" ]]; then
    main_pid="$(<"$MAIN_PIPELINE_PID_FILE")"
    log "WAIT main_training_pipeline pid=$main_pid"
    while kill -0 "$main_pid" 2>/dev/null; do
        sleep 30
    done
fi

mkdir -p "$PROJECT_DIR"
log "START task=Isaac-Velocity-Flat-Unitree-Go2-v0 mode=fast_run envs=4096 seed=46"
(
    cd "$PROJECT_DIR" || exit 1
    TERM=xterm-256color "$ISAACLAB_ROOT/isaaclab.sh" -p \
        "$ISAACLAB_ROOT/scripts/reinforcement_learning/rsl_rl/train.py" \
        --task "Isaac-Velocity-Flat-Unitree-Go2-v0" \
        --num_envs 4096 \
        --seed 46 \
        --max_iterations 600 \
        --headless \
        env.commands.base_velocity.rel_standing_envs=0.0 \
        env.commands.base_velocity.heading_command=false \
        'env.commands.base_velocity.ranges.lin_vel_x=[0.5,2.5]' \
        'env.commands.base_velocity.ranges.lin_vel_y=[0.0,0.0]' \
        'env.commands.base_velocity.ranges.ang_vel_z=[0.0,0.0]' \
        env.rewards.track_lin_vel_xy_exp.weight=3.0 \
        env.rewards.track_lin_vel_xy_exp.params.std=1.0 \
        > train.log 2>&1
)
exit_code=$?
printf '%s\n' "$exit_code" > "$PROJECT_DIR/train.exit"
log "END task=Isaac-Velocity-Flat-Unitree-Go2-v0 mode=fast_run_v2 exit=$exit_code"
