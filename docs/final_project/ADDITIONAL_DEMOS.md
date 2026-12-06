# Additional demo evidence

Eight verified additions are available: two examples per feature.

These are selected examples in prepared Gazebo scenes. They demonstrate recorded feature chains; they are not a population sample or a success-rate estimate. Each published clip passed semantic-chain, technical decoding, and visual review. Source evidence and video hashes were rechecked before export.

Navigation success is followed by a fresh stationary semantic observation and a VERIFIED terminal with navigation idle. Arrival residuals refer to the dispatched approach pose, not contact with an object. Distances use measured RGB-D support representatives. Clarification answers are scripted and labeled.

The [published-code validation](VALIDATION.md) documents that runtime revision `c8002e4` maps to byte-identical validated published source in `src`, `tests`, and `scripts`. The full hashes below identify the recorded runtime snapshot; that historical commit need not be directly browseable in the public repository.

## F1 — Example 2: Selecting the extinguisher closest to a storage rack

[Watch the demo](https://github.com/user-attachments/assets/7adc36ef-e6c8-423e-83c6-1b4c737ab613) · Command: `go to the fire extinguisher closest to the storage rack`

The chosen extinguisher is closer to the storage rack (1.09 m versus 1.83 m), although the other extinguisher is closer to the robot at task acceptance (2.85 m versus 4.27 m). These are measured RGB-D support distances. The selected target reaches VERIFIED with navigation idle.

The observed candidates were compared with reference `entity_2`; `entity_1` won with separated distance intervals. The robot-nearest candidate was `entity_0`, so this run also demonstrates the distinction from robot-nearest selection.

Final identity: `entity_1/occurrence_1`. Fresh exposure: 2.796s after navigation success. Approach residual: 0.2099m (limit 0.25m). Semantic checks: 54/54; hashed evidence files rechecked: 8.

Runtime source revision: `c8002e4edd2d6072c26ad618cd8bc0133904b3cf`. Audit SHA256: `4499c5216f875f8d7020f2b8bd82f6fea029f7bf9417df45840b0e5e4ce58dff`.

## F1 — Example 3: Selecting the trash can closest to a fire extinguisher

[Watch the demo](https://github.com/user-attachments/assets/f1f3ad70-7837-485a-b81d-00c3b1ccb04a) · Command: `go to the trash can closest to the fire extinguisher`

The robot compares two observed trash cans against the fire extinguisher and chooses the closer one (1.23 m versus 3.27 m, measured from RGB-D support). The other trash can is closer to the robot at acceptance, so robot-nearest selection would be wrong. The selected target reaches VERIFIED with navigation idle.

The observed candidates were compared with reference `entity_0`; `entity_2` won with separated distance intervals. The robot-nearest candidate was `entity_1`, so this run also demonstrates the distinction from robot-nearest selection.

Final identity: `entity_2/occurrence_2`. Fresh exposure: 1.074s after navigation success. Approach residual: 0.2118m (limit 0.25m). Semantic checks: 54/54; hashed evidence files rechecked: 8.

Runtime source revision: `c8002e4edd2d6072c26ad618cd8bc0133904b3cf`. Audit SHA256: `b8792c0103d00ab52580f90b588c6f461ae5db7c96e864fc08c74ab87b402485`.

## F2 — Example 2: Discovering an unseen extinguisher near a storage rack

[Watch the demo](https://github.com/user-attachments/assets/9ddfb6fb-d3f8-44cf-8e52-f44c1e1b4cba) · Command: `go to fire extinguisher near storage rack`

A known storage rack guides SEARCH for an extinguisher absent from accepted memory. A fresh observation discovers it during the reference-guided drive; the observation waypoint is cancelled, and the target is selected and reached with VERIFIED and navigation idle.

The target was absent from accepted object memory. Reference `entity_0` guided search. Task-bound catalog view `view_19` discovered the target during the search drive; admitted fresh perception triggered reevaluation and cancellation of that search waypoint before target navigation. Target inserted outside the initial camera field of view after reference preparation.

Final identity: `entity_1/occurrence_1`. Fresh exposure: 1.094s after navigation success. Approach residual: 0.2147m (limit 0.25m). Semantic checks: 83/83; hashed evidence files rechecked: 14.

Runtime source revision: `c8002e4edd2d6072c26ad618cd8bc0133904b3cf`. Audit SHA256: `3be3c30dc16633ac7ad1cb70a0d0e1aa18e72a4381762637e653610a463bc6c4`.

## F2 — Example 3: Discovering an unseen trash can near a forklift

[Watch the demo](https://github.com/user-attachments/assets/4a9c94f6-7aa1-48c5-9f27-dc080090b6e6) · Command: `go to trash can near forklift`

A known forklift guides SEARCH for a trash can absent from accepted memory. A fresh observation discovers it during the reference-guided drive; the observation waypoint is cancelled, and the target is selected and reached with VERIFIED and navigation idle.

The target was absent from accepted object memory. Reference `entity_0` guided search. Task-bound catalog view `view_16` discovered the target during the search drive; admitted fresh perception triggered reevaluation and cancellation of that search waypoint before target navigation. Target inserted outside the initial camera field of view after reference preparation.

Final identity: `entity_1/occurrence_1`. Fresh exposure: 1.190s after navigation success. Approach residual: 0.2225m (limit 0.25m). Semantic checks: 85/85; hashed evidence files rechecked: 14.

Runtime source revision: `c8002e4edd2d6072c26ad618cd8bc0133904b3cf`. Audit SHA256: `070e2a6eb60a04f1b1f95ed8c0e705daca6508795d6edc3ce0290001b35c4496`.

## F3 — Example 2: Recovering the same extinguisher after a 25 cm move

[Watch the demo](https://github.com/user-attachments/assets/0806fdd1-ba3f-4d90-89b3-db053776ed78) · Command: `go to fire extinguisher`

After a verified baseline arrival, a guarded 25 cm extinguisher move produces a new supported location episode. The same entity_1 is recovered from occurrence_1 to occurrence_3 through independent appearance views and partial-overlap motion evidence. A fresh arrival reaches VERIFIED with navigation idle.

Entity `entity_1` retained its identity while changing from `occurrence_1` to `occurrence_3`. Recorded relocation evidence was `partial_overlap_motion`; old observations remained unchanged. Controlled object move after a verified baseline and confirmed navigation idle.

Final identity: `entity_1/occurrence_3`. Fresh exposure: 1.074s after navigation success. Approach residual: 0.2425m (limit 0.25m). Semantic checks: 94/94; hashed evidence files rechecked: 17.

Runtime source revision: `c8002e4edd2d6072c26ad618cd8bc0133904b3cf`. Audit SHA256: `3eafd48caae90ad3713c715f358f7d7288acecac9b3d6f56b0a196462b28d8a4`.

## F3 — Example 3: Finding the moved trash can using its past relation to a forklift

[Watch the demo](https://github.com/user-attachments/assets/4858acdd-534e-4e19-8715-5e6ae71ebe83) · Command: `go to trash can that was near forklift`

After a guarded 50 cm trash-can move, the historical query recovers the same entity_1 at its new occurrence_2 and reaches VERIFIED with navigation idle. The retained past relation is supported as near the forklift (distance upper bound 1.34 m), while the current relation is contradicted (lower bound 1.58 m exceeds the 1.5 m threshold). The forklift remains fixed.

Entity `entity_1` retained its identity while changing from `occurrence_1` to `occurrence_2`. Recorded relocation evidence was `partial_overlap_motion`; old observations remained unchanged. The historical query used an observed old relation with overlapping observation intervals. Controlled object move after a verified baseline and confirmed navigation idle.

Final identity: `entity_1/occurrence_2`. Fresh exposure: 1.089s after navigation success. Approach residual: 0.2389m (limit 0.25m). Semantic checks: 103/103; hashed evidence files rechecked: 19.

Runtime source revision: `c8002e4edd2d6072c26ad618cd8bc0133904b3cf`. Audit SHA256: `6caebf794ddb28cd8af2cbf5d7070f0612a1f2248015b9b9219ceeb4b463a51c`.

## F4 — Example 2: Clarifying which fire extinguisher to approach

[Watch the demo](https://github.com/user-attachments/assets/9b759e8a-b7a7-4f91-8aa9-12a285cb5b42) · Command: `go to fire extinguisher`

The robot asks which of two observed fire extinguishers is intended. A labeled scripted answer selects entity_0 after a four-second wait; the same task continues at revision 1 and reaches VERIFIED with navigation idle.

The question clarified the target among 2 recorded candidates. A scripted answer selected `entity_0` after 4.01s; the same task continued at revision 1.

Final identity: `entity_0/occurrence_0`. Fresh exposure: 1.396s after navigation success. Approach residual: 0.2221m (limit 0.25m). Semantic checks: 53/53; hashed evidence files rechecked: 8.

Runtime source revision: `c8002e4edd2d6072c26ad618cd8bc0133904b3cf`. Audit SHA256: `3668a736bee70c2c275a67a53de708e70448eb05a331f35eb751fb82e50f5a05`.

## F4 — Example 3: Clarifying the reference before comparing two trash cans

[Watch the demo](https://github.com/user-attachments/assets/0bc24366-8afc-4676-ba07-b999cd35bea7) · Command: `go to the trash can closest to the fire extinguisher`

Two observed extinguishers make the reference ambiguous. A labeled scripted answer selects reference entity_0 after a four-second wait. The same task continues at revision 1 and compares both trash-can targets, choosing entity_2 at 1.82 m from that reference over entity_3 at 2.66 m (measured RGB-D support distances). Arrival is VERIFIED with navigation idle.

The question clarified the reference among 2 recorded candidates. A scripted answer selected `entity_0` after 4.01s; the same task continued at revision 1. All 2 target candidates remained in the comparison after the reference answer. Measured RGB-D support distances to `entity_0` were `entity_2`: 1.82m, `entity_3`: 2.66m; `entity_2` was closest, with separated distance intervals.

Final identity: `entity_2/occurrence_2`. Fresh exposure: 1.000s after navigation success. Approach residual: 0.2184m (limit 0.25m). Semantic checks: 62/62; hashed evidence files rechecked: 8.

Runtime source revision: `c8002e4edd2d6072c26ad618cd8bc0133904b3cf`. Audit SHA256: `1384f3ea585947fad19c12ed36d4c554657c8ceb7dde6ffe3fcf2ccc65cd1feb`.

The companion `additional_demo_validation.json` records the audit, original-video, and public-video hashes for each clip.
