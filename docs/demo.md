# Demo

Watch the overview for all four features, then use the full recordings below to follow each task. F3 has two recordings: a small movement test and a historical-query test.

## Overview — 1 min 29 sec

The overview has English captions and labeled speed changes. The full recordings run at their original speed. All videos are silent.

https://github.com/user-attachments/assets/d4adb20c-dc49-4790-9290-82d855837db8

## F1 — Relational selection · 1 min 1 sec

**Command:** “Go to the white chair closest to the green table.”

The robot selects the correct white chair among the observed candidates and verifies arrival. A black chair is closer to the table but fails the color requirement; another white chair is closer to the robot but farther from the table. This demonstrates selection using both appearance and distance to the named reference.

https://github.com/user-attachments/assets/5728ea42-6e20-4480-9e86-1460fd87bbd0

## F2 — Reference-guided search · 1 min 27 sec

**Command:** “Go to white chair near green table.”

The robot starts with a known green table and no chair in object memory. It searches near the reference, discovers and confirms the chair, then navigates to it. The target starts outside the camera view. This demonstrates finding a target that was initially unobserved.

https://github.com/user-attachments/assets/7377781f-6483-4131-ad9a-fbb30929c0a3

## F3 — Small movement · 1 min 20 sec

**Command:** “Go to green table.”

After a verified baseline visit, the green table moves 25 cm. The robot rejects stale arrival evidence, updates the table's location while preserving its identity, and verifies arrival at the updated approach.

https://github.com/user-attachments/assets/5cfb2a06-82cf-45a4-beac-7483a23a4e9b

## F3 — Historical query · 2 min 38 sec

**Command:** “Go to green table that was near blue table.”

Both tables move after the baseline observation. The robot uses the earlier relationship to identify the green table and approaches its current location. The green table's identity is recovered; the blue table's identity at its new location remains unresolved.

https://github.com/user-attachments/assets/a270bfce-50b8-411a-b121-87f8214b4b0a

## F4 — Clarification and continuation · 54 sec

**Command:** “Go to table.”

The robot asks for clarification between blue and green candidates. A clearly labeled scripted answer waits four seconds and selects the green option. The same task continues through navigation to verified arrival.

https://github.com/user-attachments/assets/7f824809-e1bb-4c31-9415-0461851a2ce5

## What counts as success

Each successful formal task ends with fresh stationary RGB-D verification and confirmed Nav2 idle. Navigation success alone does not establish that the correct object was reached.

These are prepared simulation scenarios, not a general reliability study. F3 uses controlled fixture movements; F4 uses a scripted response.
