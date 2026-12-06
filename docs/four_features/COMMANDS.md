# Final-project commands and scope

This profile is opt-in. It retains the existing Project3A ROS 2 Humble stack and
adds typed task evidence, search ranking, temporal memory and clarification.
Commands below are real installed entry points, not recorded acceptance results.

## Build and start

Use Ubuntu 22.04, ROS 2 Humble, and Gazebo Classic 11. Install the dependencies
listed in the repository [README](../../README.md#setup-and-build), and prepare
the external LocateAnything-3B environment and Eagle source. For moved-object
identity recovery, also provide the pinned DINOv2-small checkpoint described in
[SOURCES.md](SOURCES.md). These large external models are not included here.

Build from a clean clone. The code uses ROS's system Python; the model worker
uses the separate Python environment you configure below.

```bash
git clone https://github.com/lllingshen/project3a.git ~/project3a
cd ~/project3a
env -u PYTHONPATH -u AMENT_PREFIX_PATH -u CMAKE_PREFIX_PATH -u COLCON_PREFIX_PATH \
  PATH=/usr/bin:/bin bash --noprofile --norc -c \
  'source /opt/ros/humble/setup.bash; colcon build --symlink-install --executor sequential'
```

In every terminal, replace the example model paths with your existing local
installation before sourcing the helper. The helper does not download models.
Use one simulation at a time; stop a previous launch before starting another.

```bash
cd ~/project3a
export LOCATEANYTHING_PYTHON=/path/to/model-environment/bin/python
export LOCATEANYTHING_MODEL=/path/to/LocateAnything-3B
export LOCATEANYTHING_EAGLE=/path/to/Eagle
export DINO_MODEL_DIRECTORY=/path/to/dinov2-small-ed25f3a
source scripts/project3_env.sh
```

Start the final profile in the first terminal:

```bash
ros2 launch tb3_bringup final_project.launch.py \
  scenario:=warehouse_colors spawn_seed:=498 \
  evidence_dir:="$PWD/.runtime/final-project"
```

After the stack is ready, submit a task from a second prepared terminal:

```bash
ros2 run tb3_coordinator semantic_task 'go to the white chair closest to the green table'
```

The CLI prints task/state/question events. At ASK, type **one of the displayed
candidate IDs**; it supplies task, revision and question IDs automatically. Type
`cancel` to request a correlated stop. Wait for the terminal event and stop
confirmation. Ctrl-C closes only the CLI; it does not cancel the robot. To attach
again, omit the command (optionally specify the displayed task ID):

```bash
ros2 run tb3_coordinator semantic_task --task-id DISPLAYED_TASK_ID
```

Reset a controlled evaluation by stopping its owned launch, preserving its
evidence directory, and launching a fresh Gazebo/SLAM/memory/task process with
the same scene/start/seed and a new evidence path. Do not reuse old temporal memory
across map epochs. Do not reset a scene during an active navigation task.

## Supported request semantics

| Example | Meaning |
|---|---|
| `go to the white chair` | A unique independently verified white chair in the observed candidate scope. |
| `go to any white chair` | Any eligible white chair; unrelated candidates do not force a question. |
| `go to chair_0` | The actual displayed alias; the name itself is not class/color evidence. |
| `go to the nearest person` | Closest to the robot position bound when the task is first evaluated. |
| `go to the farthest person` | Farthest from that robot origin, within the observed eligible scope. |
| `go to the white chair closest to the green table` | Chair-to-table representative XY distance, not robot-to-chair distance. |
| `go to the chair near the green table` | Current relation with configured near distance and uncertainty. |
| `go to the chair that was next to the green table` | Identify from co-temporal old occurrences; use the chair's valid current occurrence. |
| `go to the object that can put out fire` | Explicit configured prior mapping to `fire_extinguisher`, only if registered. |

Registered categories come from the actual scene inventory. The grammar knows
chair, person, table, trash_can, forklift, fire_extinguisher and storage_rack;
knowing a word does not register it in a scene. Finite colors are white, black,
purple, green, blue, red and yellow. Function priors additionally cover lifting
things→forklift, storing cargo→storage_rack and sitting→chair. They are configured
priors, not learned universal commonsense.

Unknown categories/modifiers, negation, multiple/nested relations, between and
unspecified left/right frames return UNSUPPORTED. Evidence UNKNOWN can lead to
LOOK/SEARCH/ASK or bounded UNCONFIRMED. CONTRADICTED color cannot be approved away
by selecting an answer ID. An ambiguous reference must be resolved independently
of the target. Distances use observed depth-supported representative XY with
uncertainty, not exact simulator object centers. No global nearest guarantee is
made beyond observed candidates.

## Launch defaults and evidence boundaries

| Parameter | Final-profile default |
|---|---|
| `scenario` | `warehouse_colors` |
| `semantic_search_mode` | `semantic`; `geometric` disables region weighting for paired comparison |
| `search_budget_sec` / `search_max_attempts` | 240 s / 12 |
| `search_min_explore_sec` | 10 s |
| `task_wall_budget_sec` | 420 s, including human wait |
| `task_answer_budget_sec` | 60 s per question |
| `task_max_questions` / `task_max_looks` | 3 / 6 |
| `semantic_near_distance_m` | 1.5 m; scene-scale engineering threshold |
| `appearance_model_directory` | `$DINO_MODEL_DIRECTORY`, set to the external checkpoint directory |
| `use_rviz` / `use_gazebo_gui` | true / true |

The final profile forces `final_project=true`, `retained_search=true`, aligned
depth and RGB-D, disables startup scan, and does not automatically resume
exploration after terminal completion. `locateanything_demo.launch.py` remains
selectable with final-project and retained-search defaults false. An empty DINO
directory disables appearance-dependent recovery and cannot establish moved-ID
acceptance. Source-level encoder defaults are CPU and a 20 s timeout.

F2 weights are region=3, general=1, path=1, repeat=2, failure=2; the latter three
are subtracted. Coverage TTL is 90 s, failure TTL 60 s, fresh-frame age 5 s and
reference neighborhood radius 1.2 m. These are exposed observer node parameters
with `semantic_search_` prefixes, not all final-launch arguments. See
`F2_VALIDATION_PLAN.md` before changing a paired run configuration.

Every accepted target passes the shared evidence gate. Nav2 success starts fresh
stationary arrival verification; only a verified semantic completion may update
last_reached. UNCONFIRMED means the evidence/budget did not establish a match.
ERROR identifies sensor/model/TF/protocol/navigation problems. Stop outcomes must
be read separately: cancellation without acknowledged idle is not confirmed stop.

For calibration/version details, see `COLOR_PALETTE.md` and `TEMPORAL_MEMORY.md`.
