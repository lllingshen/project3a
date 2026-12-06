# F3 controlled runtime and offline evaluation

This document preserves the November 30 development procedure. Its
`reports/four_features/...` helpers and evidence paths refer to the archived
evaluation workspace and are not installed by a public clone. For the current
public launch instructions and recorded examples, use [COMMANDS.md](COMMANDS.md)
and [the Demo page](../demo.md).

The helper `reports/four_features/20261130T130746Z/tools/f3_fixture.py` is an
evaluation tool. It never publishes object poses, simulator labels or descriptors
to the perception/memory nodes. Do not run mutations until the current runtime
owner explicitly hands over the isolated simulation domain. No physical robot is
involved. The initial preparation performed no Gazebo mutation.

## Actual interfaces and guards

Installed Humble interfaces are `gazebo_msgs/srv/GetEntityState` and
`gazebo_msgs/srv/SetEntityState`. The existing world loads `libgazebo_ros_state.so`
under namespace `/gazebo`, giving `/gazebo/get_entity_state` and
`/gazebo/set_entity_state`. `EntityState` contains the exact model name, pose,
twist and `reference_frame`; setup uses `world`, preserves Z/orientation unless
the explicit plan specifies yaw, and zeroes model twist. Service `success=false`
is an error, never valid pose data.

Before a move the tool requires the named latest terminal task with
`nav2_idle_confirmed=true`, no active Nav2 action status, at least two seconds of
fresh stationary odometry and no recent nonzero `/cmd_vel`. It checks an exact
fixture-name allowlist, expected starting XY, conservative collision envelopes
from the actual SDF assets, walls and distance from the stopped robot. Missing
or stale evidence blocks setup. Robot/wall/link edits are prohibited.

`--execute` is required for mutation. Without it, the tool performs read-only
service checks and writes a concrete plan. A batch is applied while Gazebo
physics is paused so a swap does not generate an intermediate overlapping scene;
each pose is read back, and physics is resumed in cleanup. Partial failures and
resume failures are retained in `fixture_transaction.json`; no automatic rollback
erases the attempted scene. Only the owning operator may then resolve a failure.

## F1 session handoff and preparation

The prepared manifest uses `fixtures/F1/cross_view.world`:

| Fixture name (offline only) | Starting world XY | Role |
|---|---|---|
| `f1_black_distractor` | (0, 1.4) | Distinctive moved target |
| `f1_green_reference` | (0, 2.5) | Historical reference |
| `f1_white_robot` | (-1.8, -2.4) | Identical-chair swap variant |
| `f1_white_reference` | (1.8, 2.5) | Identical-chair swap variant |

The black/green center spacing is a scene-setup fact; the runtime must independently
establish near from its measured support. Require both categories actually
confirmed, supported identity/location and retained descriptors/support. For
history, preserve overlapping old observation intervals with a source pair no
more than 30 s apart. Do not create those observations by injecting the fixture.
If these conditions are unmet, record the exact precondition failure.

```bash
cd /home/lingshen/Documents/ChatGPT/CSE498/project3a-four-features
source reports/four_features/20261130T130746Z/tools/env.sh
TASK_TOOLS=$PWD/reports/four_features/20261130T130746Z/tools
TASK_FIXTURES=$PWD/reports/four_features/20261130T130746Z/fixtures/F3
/usr/bin/python3 "$TASK_TOOLS/f3_prepare.py"
```

Preparation only writes a manifest, seven plans and an optional occlusion world.
Set `TASK_RUN` to the actual handed-over run directory containing `model_evidence`,
`TASK_F3_OUT` to a fresh external evidence directory, and `TASK_LAST` to the actual
confirmed terminal task ID. Use the same sourced ROS domain as its owner.

```bash
/usr/bin/python3 "$TASK_TOOLS/f3_fixture.py" snapshot --run-dir "$TASK_RUN" --out "$TASK_F3_OUT" --label initial
/usr/bin/python3 "$TASK_TOOLS/f3_fixture.py" move --manifest "$TASK_FIXTURES/manifest.json" --plan "$TASK_FIXTURES/small_black.json" --after-task "$TASK_LAST" --run-dir "$TASK_RUN" --out "$TASK_F3_OUT/small_review"
```

After reviewing this read-only result, the owning operator uses a **new** output
directory and adds `--execute`. The small plan moves the black chair 0.25 m in
negative Y, away from the tightly adjacent table. The far plan requires that
new position and moves it another 1.2 m in negative Y. This is a fresh displacement
case, not a relabeling of the small-move result.

```bash
/usr/bin/python3 "$TASK_TOOLS/f3_fixture.py" move --manifest "$TASK_FIXTURES/manifest.json" --plan "$TASK_FIXTURES/small_black.json" --after-task "$TASK_LAST" --run-dir "$TASK_RUN" --out "$TASK_F3_OUT/small_edit" --execute
/usr/bin/python3 "$TASK_TOOLS/f3_fixture.py" query --run-dir "$TASK_RUN" --out "$TASK_F3_OUT/small_query" --case F3-small --command 'go to the black chair'
```

Use actual sensor-derived alias for a separate exact-ID follow-up; never derive
it from the Gazebo model name. The query helper calls the existing bounded
`runtime_case.py`, takes before/after memory snapshots and saves semantic task
events. Its timeout cancellation is distinct from an application UNCONFIRMED.
Allow normal SEARCH/LOOK to collect fresh independent views; the test harness
does not drive directly to truth-derived observation poses.

After a confirmed terminal and stop, repeat `move` with
`far_black_after_small.json`, then another black-chair query. Update `TASK_LAST`
for each transaction. A failed first attempt remains its own result. If movement
cannot be associated, report unresolved identity or UNCONFIRMED; do not loosen
the frozen appearance/vacancy thresholds.

## Negative and history variants

- `anchor_after_far.json` moves the green reference 1.2 m in negative X after the
  small/far sequence. Query `go to the black chair that was next to the green table`.
  Verify both **old** endpoints in the relation and the target's **current**
  occurrence in the goal; the old relation need not remain true at arrival.
- `both_moved_fresh.json` is a separate fresh-scene variant: black −1.2 m Y and
  green −1.2 m X in one paused transaction. It has explicit initial-position
  preconditions and must not be applied after the sequential plans.
- `swap_identical_whites.json` exchanges the two identical white-chair poses and
  orientations between stopped tasks. Evaluate physical identity offline. A
  perfectly unobserved swap can leave all images unchanged: the system has no
  observational basis to infer which instance moved. Do not claim ReID success
  from unchanged location IDs. Report unresolved/incorrect identity according to
  actual output; if no vacancy was observed, explicitly record that missing
  evidence rather than manufacturing two empty-location views.
- Occlusion needs the optional `fixtures/F3/occlusion.world`, which adds an
  original opaque test panel. It requires a separately launched controlled run;
  no panel is spawned into the handed-over F1 session by this helper. The
  `occlude_black.json`/`unocclude_black.json` plans move only that panel. The chair
  remains physically unchanged. Confirm an actual fresh camera view is blocked
  and inspect `vacancy_observation`: OCCLUDED/INCONCLUSIVE is expected, not VACATED.

To launch that optional fixture after stopping the previous owned stack, use the
existing stack entry point with the same final feature configuration:

```bash
ros2 launch tb3_bringup full_stack.launch.py mode:=locateanything world:="$TASK_FIXTURES/occlusion.world" final_project:=true retained_search:=true semantic_search_mode:=semantic rgbd_camera:=true localization_mode:=depth appearance_model_directory:="$DINO_MODEL_DIRECTORY" memory_classes:='["chair","table"]' x_pose:=0 y_pose:=-1.4 yaw_pose:=1.57079632679 startup_scan:=false auto_resume_exploration:=false search_budget_sec:=240 search_max_attempts:=12 task_wall_budget_sec:=420 use_rviz:=true use_gazebo_gui:=true evidence_dir:="$TASK_RUN/model_evidence"
```

This is a runnable fixture command, not a claim that it has been executed.

## Evidence and scoring

```bash
/usr/bin/python3 "$TASK_TOOLS/f3_fixture.py" analyze --before "$TASK_F3_OUT/initial/temporal_memory_latest.json" --after "$TASK_F3_OUT/small_query/after_memory/temporal_memory_latest.json" --model-log "$TASK_RUN/model_evidence/locateanything.jsonl" --out "$TASK_F3_OUT/small_analysis.json"
```

Keep the continuous passive recorder and original RGB/depth/TF files. The summary
lists entity/occurrence changes, temporal events and support-ray observations;
it does not automatically award visual-identity or navigation PASS. Check actual
entity continuity, fresh occurrence, inactive old episode, mutual appearance
margin, independent new views, at least two supported vacancy views, competing
identities and certificate invalidation. Report old-location navigation attempts,
identity errors and abstentions separately from Nav2 and semantic arrival.

Support-point coordinates are observed surfaces, not simulator object centers.
Both-moving history needs old-old geometry and current target navigation. Map
correction alone must not be counted as physical movement. Results from the
stationary black-chair failure in `evidence/F3_stationary_black_heldout` remain
held-out failures; the harness and later typed quality-error fix do not erase it.
