#!/usr/bin/env bash

set -uo pipefail

ISAACLAB_ROOT=/root/IsaacLab
DATA_ROOT=/root/gpufree-data
PIPELINE_PID_FILE="$DATA_ROOT/pipeline.pid"
EXTENDED_PIPELINE_PID_FILE="$DATA_ROOT/extended_pipeline.pid"
RECORD_LOG="$DATA_ROOT/project_recording.log"

log() {
    printf '%s %s\n' "$(date '+%F %T')" "$*" | tee -a "$RECORD_LOG"
}

latest_run() {
    local root="$1"
    find "$root" -mindepth 1 -maxdepth 1 -type d -printf '%T@ %p\n' \
        | sort -n \
        | tail -n 1 \
        | cut -d' ' -f2-
}

record_checkpoint() {
    local project_dir="$1"
    local experiment="$2"
    local play_task="$3"
    local checkpoint_name="$4"
    local label="$5"
    local seed="$6"
    local video_length="$7"
    shift 7

    local run_dir
    run_dir="$(latest_run "$project_dir/logs/rsl_rl/$experiment")"
    local source_checkpoint="$run_dir/$checkpoint_name"
    local artifact_dir="$project_dir/artifacts/$label"
    mkdir -p "$artifact_dir"
    if [[ -f "$artifact_dir/play.exit" ]] \
        && [[ "$(<"$artifact_dir/play.exit")" == "0" ]] \
        && find "$artifact_dir" -type f -name '*.mp4' -print -quit | grep -q .; then
        log "SKIP task=$play_task label=$label reason=already_recorded"
        return 0
    fi
    cp "$source_checkpoint" "$artifact_dir/$checkpoint_name"

    log "RECORD task=$play_task checkpoint=$checkpoint_name label=$label"
    (
        cd "$project_dir" || exit 1
        TERM=xterm-256color "$ISAACLAB_ROOT/isaaclab.sh" -p \
            "$ISAACLAB_ROOT/scripts/reinforcement_learning/rsl_rl/play.py" \
            --task "$play_task" \
            --num_envs 1 \
            --seed "$seed" \
            --checkpoint "$artifact_dir/$checkpoint_name" \
            --video \
            --video_length "$video_length" \
            --headless \
            "$@" \
            > "$artifact_dir/play.log" 2>&1
    )
    local exit_code=$?
    printf '%s\n' "$exit_code" > "$artifact_dir/play.exit"
    log "RECORDED task=$play_task label=$label exit=$exit_code"
}

if [[ -f "$EXTENDED_PIPELINE_PID_FILE" ]]; then
    pipeline_pid="$(<"$EXTENDED_PIPELINE_PID_FILE")"
    log "WAIT extended_training_pipeline pid=$pipeline_pid"
    while kill -0 "$pipeline_pid" 2>/dev/null; do
        sleep 30
    done
elif [[ -f "$PIPELINE_PID_FILE" ]]; then
    pipeline_pid="$(<"$PIPELINE_PID_FILE")"
    log "WAIT training_pipeline pid=$pipeline_pid"
    while kill -0 "$pipeline_pid" 2>/dev/null; do
        sleep 30
    done
fi

record_checkpoint "$DATA_ROOT/project_29_g1_rough" "g1_rough" \
    "Isaac-Velocity-Rough-G1-Play-v0" "model_0.pt" "early" 142 500
record_checkpoint "$DATA_ROOT/project_29_g1_rough" "g1_rough" \
    "Isaac-Velocity-Rough-G1-Play-v0" "model_750.pt" "mid" 142 500
record_checkpoint "$DATA_ROOT/project_29_g1_rough" "g1_rough" \
    "Isaac-Velocity-Rough-G1-Play-v0" "model_1500.pt" "final" 142 500

record_checkpoint "$DATA_ROOT/project_30_go2_rough" "unitree_go2_rough" \
    "Isaac-Velocity-Rough-Unitree-Go2-Play-v0" "model_0.pt" "early" 143 500
record_checkpoint "$DATA_ROOT/project_30_go2_rough" "unitree_go2_rough" \
    "Isaac-Velocity-Rough-Unitree-Go2-Play-v0" "model_500.pt" "mid" 143 500
record_checkpoint "$DATA_ROOT/project_30_go2_rough" "unitree_go2_rough" \
    "Isaac-Velocity-Rough-Unitree-Go2-Play-v0" "model_1000.pt" "final" 143 500

# A random rough-terrain play seed can place environment 0 on a visually flat tile.
# Force one inverted-pyramid stair tile so the robot starts in the center and
# receives a forward command that makes it climb outward.
stairs_args=(
    env.scene.terrain.terrain_generator.num_rows=1
    env.scene.terrain.terrain_generator.num_cols=1
    'env.scene.terrain.terrain_generator.difficulty_range=[0.6,0.6]'
    env.scene.terrain.terrain_generator.sub_terrains.pyramid_stairs.proportion=0.0
    env.scene.terrain.terrain_generator.sub_terrains.pyramid_stairs_inv.proportion=1.0
    env.scene.terrain.terrain_generator.sub_terrains.boxes.proportion=0.0
    env.scene.terrain.terrain_generator.sub_terrains.random_rough.proportion=0.0
    env.scene.terrain.terrain_generator.sub_terrains.hf_pyramid_slope.proportion=0.0
    env.scene.terrain.terrain_generator.sub_terrains.hf_pyramid_slope_inv.proportion=0.0
)

record_checkpoint "$DATA_ROOT/project_29_g1_rough" "g1_rough" \
    "Isaac-Velocity-Rough-G1-Play-v0" "model_1500.pt" "stairs_final" 242 700 \
    "${stairs_args[@]}"
record_checkpoint "$DATA_ROOT/project_30_go2_rough" "unitree_go2_rough" \
    "Isaac-Velocity-Rough-Unitree-Go2-Play-v0" "model_1000.pt" "stairs_final" 243 700 \
    "${stairs_args[@]}"

record_checkpoint "$DATA_ROOT/project_31_franka_lift" "franka_lift" \
    "Isaac-Lift-Cube-Franka-Play-v0" "model_0.pt" "early" 144 200
record_checkpoint "$DATA_ROOT/project_31_franka_lift" "franka_lift" \
    "Isaac-Lift-Cube-Franka-Play-v0" "model_500.pt" "mid" 144 200
record_checkpoint "$DATA_ROOT/project_31_franka_lift" "franka_lift" \
    "Isaac-Lift-Cube-Franka-Play-v0" "model_1000.pt" "final" 144 200

record_checkpoint "$DATA_ROOT/project_31_franka_drawer" "franka_open_drawer" \
    "Isaac-Open-Drawer-Franka-Play-v0" "model_0.pt" "early" 145 200
record_checkpoint "$DATA_ROOT/project_31_franka_drawer" "franka_open_drawer" \
    "Isaac-Open-Drawer-Franka-Play-v0" "model_200.pt" "mid" 145 200
record_checkpoint "$DATA_ROOT/project_31_franka_drawer" "franka_open_drawer" \
    "Isaac-Open-Drawer-Franka-Play-v0" "model_399.pt" "final" 145 200

record_checkpoint "$DATA_ROOT/project_32_go2_fast_flat_v2" "unitree_go2_flat" \
    "Isaac-Velocity-Flat-Unitree-Go2-Play-v0" "model_0.pt" "early" 146 500 \
    env.commands.base_velocity.heading_command=false \
    'env.commands.base_velocity.ranges.lin_vel_x=[2.0,2.0]' \
    'env.commands.base_velocity.ranges.lin_vel_y=[0.0,0.0]' \
    'env.commands.base_velocity.ranges.ang_vel_z=[0.0,0.0]'
record_checkpoint "$DATA_ROOT/project_32_go2_fast_flat_v2" "unitree_go2_flat" \
    "Isaac-Velocity-Flat-Unitree-Go2-Play-v0" "model_300.pt" "mid" 146 500 \
    env.commands.base_velocity.heading_command=false \
    'env.commands.base_velocity.ranges.lin_vel_x=[2.0,2.0]' \
    'env.commands.base_velocity.ranges.lin_vel_y=[0.0,0.0]' \
    'env.commands.base_velocity.ranges.ang_vel_z=[0.0,0.0]'
record_checkpoint "$DATA_ROOT/project_32_go2_fast_flat_v2" "unitree_go2_flat" \
    "Isaac-Velocity-Flat-Unitree-Go2-Play-v0" "model_599.pt" "final" 146 500 \
    env.commands.base_velocity.heading_command=false \
    'env.commands.base_velocity.ranges.lin_vel_x=[2.0,2.0]' \
    'env.commands.base_velocity.ranges.lin_vel_y=[0.0,0.0]' \
    'env.commands.base_velocity.ranges.ang_vel_z=[0.0,0.0]'

log "ALL DEFAULT VIDEOS COMPLETE"
