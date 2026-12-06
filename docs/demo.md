# Demo

Watch the overview for all four features, then use the full recordings below to follow each task. Each feature has an original example and two additional warehouse examples. F3 also includes the original historical-query recording.

<!-- demo-example-index:start -->
| Feature | Original | Warehouse example 2 | Warehouse example 3 |
| --- | --- | --- | --- |
| F1 | [Example 1](#f1-example-1) | [Example 2](#f1-example-2) | [Example 3](#f1-example-3) |
| F2 | [Example 1](#f2-example-1) | [Example 2](#f2-example-2) | [Example 3](#f2-example-3) |
| F3 | [Example 1](#f3-example-1) | [Example 2](#f3-example-2) | [Example 3](#f3-example-3) |
| F4 | [Example 1](#f4-example-1) | [Example 2](#f4-example-2) | [Example 3](#f4-example-3) |

F3 also has an [original historical-query example](#f3-original-history).
<!-- demo-example-index:end -->

## Overview — 1 min 29 sec

https://github.com/user-attachments/assets/d4adb20c-dc49-4790-9290-82d855837db8

<a name="f1-example-1"></a>

## F1 — Relational selection · 1 min 1 sec

**Command:** “Go to the white chair closest to the green table.”

The robot selects the correct white chair among the observed candidates and verifies arrival. A black chair is closer to the table but fails the color requirement; another white chair is closer to the robot but farther from the table. This demonstrates selection using both appearance and distance to the named reference.

https://github.com/user-attachments/assets/5728ea42-6e20-4480-9e86-1460fd87bbd0

<a name="f2-example-1"></a>

## F2 — Reference-guided search · 1 min 27 sec

**Command:** “Go to white chair near green table.”

The robot starts with a known green table and no chair in object memory. It searches near the reference, discovers and confirms the chair, then navigates to it. After reference preparation, the target is inserted outside the camera view as controlled scene setup; its coordinates and identity are not inserted into robot memory. This demonstrates finding a target that was initially unobserved.

https://github.com/user-attachments/assets/7377781f-6483-4131-ad9a-fbb30929c0a3

<a name="f3-example-1"></a>

## F3 — Small movement · 1 min 20 sec

**Command:** “Go to green table.”

After a verified baseline visit, the green table moves 25 cm. The robot rejects stale arrival evidence, updates the table's location while preserving its identity, and verifies arrival at the updated approach.

https://github.com/user-attachments/assets/5cfb2a06-82cf-45a4-beac-7483a23a4e9b

<a name="f3-original-history"></a>

## F3 — Historical query · 2 min 38 sec

**Command:** “Go to green table that was near blue table.”

Both tables move after the baseline observation. The robot uses the earlier relationship to identify the green table and approaches its current location. The green table's identity is recovered; the blue table's identity at its new location remains unresolved.

https://github.com/user-attachments/assets/a270bfce-50b8-411a-b121-87f8214b4b0a

<a name="f4-example-1"></a>

## F4 — Clarification and continuation · 54 sec

**Command:** “Go to table.”

The robot asks for clarification between blue and green candidates. A clearly labeled scripted answer waits four seconds and selects the green option. The same task continues through navigation to verified arrival.

https://github.com/user-attachments/assets/7f824809-e1bb-4c31-9415-0461851a2ce5

<!-- additional-warehouse-examples:start -->
## Additional warehouse examples

Each feature has two additional examples below, using warehouse objects and different task situations. The original examples above remain available.

<a name="f1-example-2"></a>

### F1 example 2 — Selecting the extinguisher closest to a storage rack · 23 sec

**Command:** “go to the fire extinguisher closest to the storage rack”

The chosen extinguisher is closer to the storage rack (1.09 m versus 1.83 m), although the other extinguisher is closer to the robot at task acceptance (2.85 m versus 4.27 m). These are measured RGB-D support distances. The selected target reaches VERIFIED with navigation idle.

https://github.com/user-attachments/assets/7adc36ef-e6c8-423e-83c6-1b4c737ab613

<a name="f1-example-3"></a>

### F1 example 3 — Selecting the trash can closest to a fire extinguisher · 29 sec

**Command:** “go to the trash can closest to the fire extinguisher”

The robot compares two observed trash cans against the fire extinguisher and chooses the closer one (1.23 m versus 3.27 m, measured from RGB-D support). The other trash can is closer to the robot at acceptance, so robot-nearest selection would be wrong. The selected target reaches VERIFIED with navigation idle.

https://github.com/user-attachments/assets/f1f3ad70-7837-485a-b81d-00c3b1ccb04a

<a name="f2-example-2"></a>

### F2 example 2 — Discovering an unseen extinguisher near a storage rack · 33 sec

**Command:** “go to fire extinguisher near storage rack”

A known storage rack guides SEARCH for an extinguisher absent from accepted memory. A fresh observation discovers it during the reference-guided drive; the observation waypoint is cancelled, and the target is selected and reached with VERIFIED and navigation idle.

https://github.com/user-attachments/assets/9ddfb6fb-d3f8-44cf-8e52-f44c1e1b4cba

<a name="f2-example-3"></a>

### F2 example 3 — Discovering an unseen trash can near a forklift · 29 sec

**Command:** “go to trash can near forklift”

A known forklift guides SEARCH for a trash can absent from accepted memory. A fresh observation discovers it during the reference-guided drive; the observation waypoint is cancelled, and the target is selected and reached with VERIFIED and navigation idle.

https://github.com/user-attachments/assets/4a9c94f6-7aa1-48c5-9f27-dc080090b6e6

<a name="f3-example-2"></a>

### F3 example 2 — Recovering the same extinguisher after a 25 cm move · 1 min 32 sec

**Command:** “go to fire extinguisher”

After a verified baseline arrival, a guarded 25 cm extinguisher move produces a new supported location episode. The same entity_1 is recovered from occurrence_1 to occurrence_3 through independent appearance views and partial-overlap motion evidence. A fresh arrival reaches VERIFIED with navigation idle.

https://github.com/user-attachments/assets/0806fdd1-ba3f-4d90-89b3-db053776ed78

<a name="f3-example-3"></a>

### F3 example 3 — Finding the moved trash can using its past relation to a forklift · 1 min 42 sec

**Command:** “go to trash can that was near forklift”

After a guarded 50 cm trash-can move, the historical query recovers the same entity_1 at its new occurrence_2 and reaches VERIFIED with navigation idle. The retained past relation is supported as near the forklift (distance upper bound 1.34 m), while the current relation is contradicted (lower bound 1.58 m exceeds the 1.5 m threshold). The forklift remains fixed.

https://github.com/user-attachments/assets/4858acdd-534e-4e19-8715-5e6ae71ebe83

<a name="f4-example-2"></a>

### F4 example 2 — Clarifying which fire extinguisher to approach · 37 sec

**Command:** “go to fire extinguisher”

The robot asks which of two observed fire extinguishers is intended. A labeled scripted answer selects entity_0 after a four-second wait; the same task continues at revision 1 and reaches VERIFIED with navigation idle.

https://github.com/user-attachments/assets/9b759e8a-b7a7-4f91-8aa9-12a285cb5b42

<a name="f4-example-3"></a>

### F4 example 3 — Clarifying the reference before comparing two trash cans · 28 sec

**Command:** “go to the trash can closest to the fire extinguisher”

Two observed extinguishers make the reference ambiguous. A labeled scripted answer selects reference entity_0 after a four-second wait. The same task continues at revision 1 and compares both trash-can targets, choosing entity_2 at 1.82 m from that reference over entity_3 at 2.66 m (measured RGB-D support distances). Arrival is VERIFIED with navigation idle.

https://github.com/user-attachments/assets/0bc24366-8afc-4676-ba07-b999cd35bea7

<!-- additional-warehouse-examples:end -->

## What counts as success

Each successful formal task ends with fresh stationary RGB-D verification and confirmed Nav2 idle. Navigation success alone does not establish that the correct object was reached.

These are prepared simulation scenarios, not a general reliability study. F2 uses guarded target insertions outside the initial camera view after reference preparation; F3 uses controlled fixture movements; F4 uses a scripted response.

The [additional-demo evidence review](final_project/ADDITIONAL_DEMOS.md) records the measured feature checks, arrival evidence, video hashes, and scope of the eight new recordings.
