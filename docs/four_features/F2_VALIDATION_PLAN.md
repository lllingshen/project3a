# F2: query-conditioned observation planning

This is the November 30 development plan. Paths under `reports/four_features/`
refer to the archived evaluation workspace, not files shipped in a public clone.
See [the Demo page](../demo.md) for the actual recorded results and
[COMMANDS.md](COMMANDS.md) for public launch instructions.

This is a validation plan and source/unit-test record. It does not claim that the paired Gazebo runs below have passed. Runtime outcomes belong in the final experiment table.

## Implemented behavior

The opt-in final profile publishes a validated task/revision context. The observer ranks up to 128 existing frontiers, up to 32 supplemental views (the adapter evaluates at most five eligible tracks per tick), and 48 safe ring views around an independently verified reference. LOOK can use a confirmed entity whose color/identity is still unresolved: current-epoch snapshot geometry and retained camera viewpoints generate an independent supplemental view. Alias IDs do not multiply its view budget. A position is only an observation proposal, never object-selection evidence.

The existing frontier node remains the sole Nav2 motion owner. It validates footprint/costmap connectivity, map frame, request freshness, and Nav2 readiness before dispatch. During an active semantic lease it considers the ranked proposal before ordinary geometric frontiers. Cancellation blocks replacement dispatch until the old Nav2 action actually terminates or is rejected. Default `final_project:=false` leaves the original priority path in place.

All score components lie in [0,1]:

`score = 3*region + 1*general - 1*path - 2*repeat - 2*failure`.

`region` is the fraction of nine sample points around the verified anchor that fit the calibrated horizontal camera view and have clear 2D map rays, discounted by prior usable views. It is a visibility proxy, not a 3D occlusion certificate. `general` is the unknown-cell fraction in a local 11x11 grid; `path` is known-free grid route length divided by 8 m, capped at 1; `repeat` penalizes nearby views with similar headings; `failure` penalizes recently aborted or timed-out positions. A 2D route is a feasibility prefilter; Nav2 still decides whether the actual robot can execute it.

An UNKNOWN/NONE reference supplies no anchor/ring and leaves ordinary geometric frontier motion to its existing owner while searching the relevant category. Those ordinary goals do not spend the two-view synthetic observation budget reserved for a later verified reference; relevant measured supplemental LOOK views remain available. AMBIGUOUS references yield no semantic proposal and must go through task clarification. The geometric ablation retains the same feasible candidate pool and verifier, setting only the region weight to zero. This isolates query-conditioned ranking; it is not a comparison against an otherwise different navigation stack.

## Evidence and ownership contract

- `/semantic_task/search_context`: transient-local JSON with task_id, task_revision, active, map_epoch, mode, target category/attributes, reference_status, optional verified reference position/source observation IDs/geometry version, relation, search_class, pending_ids, and geometry_version. An inactive envelope needs only task_id, task_revision, active=false. Valid active heartbeats expire after 5 wall-clock seconds.
- `/semantic_task/perception_event`: exact owner/revision/epoch/geometry versions, new observation_id, positive image stamp, **map-frame image-time camera pose**, camera_usable=true, perception_success=true, and occluded=false. The pure `coverage_visibility` helper derives camera usability/occlusion from the actual aligned depth: at least 40% valid rays; no 90%-dominant near barrier or nearer-than-region surface; verified reference inside horizontal FOV. It uses a central vertical band, without inventing object height. This is a conservative depth visibility proxy, not a full 3D visibility proof. Images older than 5 seconds or older than context activation do not count. Arrival, retries on old images, unusable/occluded frames, and model failures cannot mark a region inspected.
- Coverage is keyed by task/revision/epoch/reference geometry and relevant geometry version. A same-owner pause withdraws proposals while retaining inspected views and failure penalties; resumption rejects delayed pause-time images. Changed task, revision, epoch, reference or geometry resets coverage. It expires after 90 seconds and on changed local occupancy. Repeated images are rejected; poses within 0.25 m and 15 degrees do not add an independent view. Failure penalties expire after 60 seconds. This supports bounded search, not global absence.
- `/semantic_task/search_diagnostics` records candidate pose/heading, source, all score terms, weights, selected request ID, task ownership and usable-view count. `/locateanything/observation_request` retains the original seven-field protocol. Actual dispatched events alone spend the existing 8-total, 2-per-track, 120-second observer budget. The task search budget is separate and unchanged by this module. Catalog work blocks another observation for at most 30 seconds; it never turns a failed perception into negative evidence.

Node parameters are `semantic_search_enabled` (default false) and `semantic_search_` plus region, general, path, repeat, failure, path_scale_m, region_radius_m (1.2), coverage_ttl_sec (90), failure_ttl_sec (60), frame_max_age_sec (5). Weights are heuristic, exposed for review, and must be frozen before held-out trials.

## Three paired controlled cases

The runtime harness must record actual world asset/pose manifests, start pose, seed, source commit, model/checkpoint/config hashes and warmup state for every run. Ground-truth model poses/names are allowed only in scene creation and offline scoring. The runtime planner receives sensor maps and independently verified semantic memory.

| Pair | Layout and start constraint | Query and intended distinction |
|---|---|---|
| P1 | Existing warehouse assets; green table moved near the white chair, with model-center separation 1.188 m. | `go to the white chair near the green table`; useful reference neighborhood. The reference still must be verified from sensors. |
| P2 | Original warehouse colors layout: green table far from the white chair, with the blue-table distractor retained. | Same query; misleading reference neighborhood, where inspecting the anchor must not imply a correct nearby target. |
| P3 | Original warehouse colors layout with only the green-table model removed. | Same query; unavailable reference should retain ordinary geometric exploration, never invent an anchor. |

These are the final harness cases, replacing the preliminary junction/mirror layout sketches. All start at (-1.8, 1.0, 0 rad); seeds are 1101, 1102 and 1103. Exact XML poses and hashes are in `reports/four_features/20261130T130746Z/fixtures/F2_final/controlled_setup.json`. Model-center distances describe scene setup only; runtime decisions use measured semantic geometry and uncertainty.

For each pair reset Gazebo/SLAM/memory/task/coverage; start the exact same scene and pose twice; alternate semantic-first/geometric-first order across pairs. Hold the model, verifier, finite palette, camera configuration, budgets, seeds and candidate feasibility code constant. Use the final-project launch with `semantic_search_mode:=semantic` and `semantic_search_mode:=geometric`. Freeze a 240-second wall-clock task budget and 12 query attempts (or record the final profile values before running; never change one arm only). The unchanged observer budget is a separate limit.

Save event JSONL, all selected candidate score records, active task transitions, map/TF provenance, source images, model health, Nav2 goals/results and every velocity message. Report per arm: whether verified reference-region observation occurred; first feasible ranked pose; first actually dispatched pose; first newly usable target evidence time; verified semantic selection; Nav2 result; elapsed time; path distance from odometry; model/query calls; usable inspections; terminal cause. Distinguish semantic success from navigation arrival. A harness timeout is TIMEOUT, not NOT_FOUND.

Also freeze one real sensor map/memory/frontier/robot snapshot and run ranking with only the independently verified reference changed. Save both ranked lists: different target-reference geometry should change pose/rank/heading with map and robot fixed. The synthetic counterpart already passes in `test_frozen_map_reference_change_changes_ranked_pose_and_heading`; that unit result does not substitute for a real frozen sensor replay.

## Frozen runtime version and subsequent coverage correction

The initial paired harness used the immutable source snapshot at `de264c5dbe59999cbbcdec3585c52885e82dd3ac`. That version admits usable fresh camera observations, but its inactive/resume callbacks reset coverage across coordinator query retries. Its P1 semantic arm also terminated on an appearance-input-quality error. The P1 pair is retained as development evidence of that exact version; it cannot demonstrate persistent repeat penalties across retries. The corrected six-arm matrix must start in a separate directory with one new frozen version used for every arm, without overwriting the earlier recordings.

The subsequent working-tree correction preserves coverage across a minimal inactive envelope and same-key resumption, while retaining resets on changed task/revision/map/reference/geometry and rejecting delayed images from the pause. Eight added callback cases exercise retention and seven dependency changes. The focused planner/observer regression passes 166 tests. This is source/callback evidence only; separate live pause/resume checks and later-version paired results must be reported separately.

Version `3692ea5018b47d91ebed2fe75c303abda8c423b9` includes that correction and treats unusable appearance crops as unavailable evidence. Its first P1 semantic arm was explicitly cancelled and retained as development when a producer/consumer contract bug was found: real memory observation IDs contain comma-separated box edges, which the observer context parser rejected. The narrow subsequent fix accepts commas only in bounded source observation IDs; ownership IDs remain strict. The regression exercises actual `Memory.remember`, semantic snapshot serialization, coordinator publication, and complete observer context parsing. All 174 focused tests pass. Final paired results must use the later frozen commit consistently in all six arms.

## Scope and references

[VLMaps](https://vlmaps.github.io/) fuses visual-language features with reconstructed geometry to support language-indexed spatial goals. [L3MVN](https://arxiv.org/abs/2304.05501) uses language-derived semantic information to select exploration frontiers. These primary sources motivate separating semantic evidence, map geometry and exploration choice. This project implements a bounded reference-conditioned heuristic with existing occupancy/camera checks; it does not reproduce their dense feature maps, learned policies, LLM priors or reported benchmarks.
