# Four recording storyboards

These are recording scripts, not completed videos or acceptance results.
All four `demo_url` values are empty in `feature_status.json`. Record genuine
sensor/decision output, including unsuccessful attempts; label any later rerun.
Do not edit a failure out of a supposedly continuous successful run.

Use the launch and `semantic_task` CLI in `COMMANDS.md`. Show Gazebo/RViz, the RGB
camera and task events together. Save original timestamps, scene/start/seed,
source manifest, input view IDs, current entity/occurrence IDs, selected goals,
questions/replies and arrival/stop results. A fixture manifest may record true
object placement for offline evaluation; runtime nodes receive only sensors and
semantic evidence. Do not use simulator names/poses to populate runtime memory.

## Demo 1 — A relation across different views (F1)

**Setup before recording:** stage at least two white chairs and one green table,
plus a black chair closer to the table. Arrange robot-nearest and table-nearest
white chairs differently. This is a controlled acceptance fixture, not a claim
that the default scene already contains all these objects. Obtain independent
views and show that target and reference source images differ.

1. Show confirmed/pending status, measured color and the source views.
2. Run `ros2 run tb3_coordinator semantic_task 'go to the white chair closest to the green table'`.
3. Show independently bound table ID, chair-to-table distances, uncertainty and
   exclusion of the black distractor. The selected chair should be table-nearest.
4. Record Nav2 arrival and the separate fresh semantic verification. If a tie or
   relevant pending chair remains, show LOOK/ASK/UNCONFIRMED honestly.

**Optional second take:** add another plausible green table; show a reference
question instead of silent selection. Record both take IDs.

## Demo 2 — The request changes where exploration goes (F2)

**Setup:** use the paired fixture and reset policy in `F2_VALIDATION_PLAN.md`.
Record a known reference, an unseen target and feasible competing frontiers.
Keep verifier, model, budgets and start identical between semantic/geometric arms.

1. Show that no eligible requested target is in memory and identify the verified
   reference from sensor observations.
2. Run `ros2 run tb3_coordinator semantic_task 'go to the white chair near the green table'`.
3. Show candidate score components and the first actually dispatched safe view.
   A proposal alone does not prove execution or inspected coverage.
4. Show fresh usable RGB-D evidence and perception event before coverage is marked.
5. Display the same case's geometric-arm trace beside the semantic trace, with
   actual elapsed time, path length, model calls and outcome. Keep failures.

One edited example illustrates behavior; the required experiment remains three
paired layouts (six runs). Missing reference should show documented fallback,
not a fabricated semantic-region advantage.

## Demo 3 — A moved object and its old relation (F3)

**Setup:** use a distinctive chair and a table in a controlled scene. Capture
both with overlapping old observation intervals. Freeze appearance thresholds
before the held-out session. Record the old entity ID and occurrence ID.

1. Complete the first task and stop. Between tasks, use the controlled scene
   setup to move the chair; move the table in the historical variant. Preserve
   this change in the offline fixture manifest, not a runtime input channel.
2. Obtain two useful old-location views and two independent new-location views.
   Show support-ray state, appearance match/margin and competing hypotheses.
3. Run `ros2 run tb3_coordinator semantic_task 'go to the chair that was next to the green table'`.
4. Show the **same accepted entity**, different current occurrence, old historical
   chair/table endpoints, and current target goal. Never claim success if the
   association remains unresolved or the old support was merely occluded.
5. Record fresh arrival verification. Make a separate small-displacement take
   (inside the old 0.45 m association radius) and a separated-location take.

The negative counterpart is an identical-object swap: show unresolved identity
and no navigation to a stale location. This is the correct outcome when evidence
cannot distinguish instances, not an omitted demo failure.

## Demo 4 — Ask, continue the same task, and cancel (F4)

**Setup:** two current confirmed chairs satisfying the same request. Show their
observed images/IDs without inventing a descriptive difference.

1. Run `ros2 run tb3_coordinator semantic_task 'go to the chair'`.
2. Show ASK and stopped robot. Type one displayed candidate ID into the CLI.
3. Show the same task_id with incremented task_revision, current re-evaluation,
   navigation and fresh arrival verification. An answer binds identity while
   retaining the original hard constraints.
4. In a separate take request `go to the purple chair` in a scene without one.
   Show rejection of black/white candidates and bounded UNCONFIRMED or an actual
   infrastructure ERROR; never call either a successful purple-chair visit.
5. During a separate active task type `cancel`. Show cancellation ownership and
   confirmed idle/stop. A full acceptance record tests SEARCH, LOOK, ASK and
   NAVIGATE individually; one short take does not cover all four states.

If the CLI closes, reattach using `ros2 run tb3_coordinator semantic_task` and
enter `cancel`. Ctrl-C by itself only closes the client.
