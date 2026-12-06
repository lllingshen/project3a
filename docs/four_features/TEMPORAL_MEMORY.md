# Temporal identity, location episodes and appearance

References below to `reports/four_features/` describe archived development
evidence. They are not required files in a public clone. The current launch
instructions are in [COMMANDS.md](COMMANDS.md).

This opt-in component supports observations within one fixed odometry/map epoch.
It is not continuous tracking, cross-session re-identification, or guaranteed
identity recovery after an indistinguishable swap.

`Memory(temporal_memory=TemporalMemory(...))` chooses a spatial episode **before**
legacy observation averaging. The old profile remains unchanged when the argument
is omitted. A displacement greater than `max(0.12 m, 3 * radial uncertainty)`
creates an unresolved hypothesis, including a 0.25 m displacement within the old
0.45 m association radius. Measurements within an episode use its recent median;
coordinates from old and new episodes are never blended. Final-profile relocation
is committed after the whole catalog has been admitted, so later detections in
the same frame participate in mutual-best competition. Independent observations
still require at least 0.25 m robot translation. Different visible surfaces can
exceed the motion tolerance: this deliberately produces uncertainty rather than
asserting identity. A bounded exception requires registered (zero-transform) 3-D support overlap,
at least three stable XY extrema, bidirectional reliable support coverage and
near-zero correspondence shift. It preserves the old measured representative
without averaging a newly exposed surface into it. No free ICP transform is used.
The development partial-chair fixture passes this rule; translating the same
partial cloud by 0.15/0.25/0.40 m in either XY axis fails it. This is still not
general shape tracking; more complete shape/noise calibration is needed.

Stable `Entity` records hold aliases, measured attributes and a bounded appearance
bank. `Occurrence` records retain fixed-odom support, timestamps, validity and
versions. Immutable `Observation` records hold source view/crop coordinates,
synchronized provenance, camera transform, measured attributes and descriptors.
Request text remains only legacy request history and is never attribute evidence.
Each accepted entity has one current occurrence; unresolved alternatives remain
explicit. Co-visible detections produce persistent cannot-link constraints.

Relocation requires a mutual-best appearance association, cosine >= 0.88,
best-versus-second and reverse-candidate margin >= 0.08, at least two independent
new observations, and two independent old-location vacancy checks. Every selected
independent new observation must pass appearance matching. The second-view class
promotion can complete relocation, but is not lowered or bypassed. Stable public
aliases are retained and old-location frames are removed from the active gallery;
old temporal observations remain in history. New observations can invalidate
location/certificate versions before relocation has been established.

Vacancy uses up to 64 old **3-D surface support points**, projected through the
fresh image-time odom-to-optical-camera transform. It requires >= 12 distinct
reliable pixel rays, >= 75% original support coverage, >= 85% rays farther than
the old support by 0.12 m, and no closer rays. Depth is a robust 3x3 median with
at least seven valid pixels. Invalid depth, outside FOV, incompatible epoch, bad
pose or RGB/depth skew above 5 ms are NOT_CHECKED. Nearer geometry is OCCLUDED;
remaining/partially cleared support is INCONCLUSIVE. Two useful views separated
by 0.25 m are required. This checks the observed surfaces, not every hidden part
of an object. A centroid-only legacy record cannot establish vacancy.

History compares **both old endpoint occurrences**, requiring overlapping
first/last observation intervals and source observations no more than 30 seconds
apart. This is an explicit quasi-static cross-view assumption. The resolver then
uses the selected entity's current valid occurrence. Current table coordinates
are never substituted for its historical coordinates. Map<-odom corrections
reproject positions and invalidate map geometry without declaring physical motion;
the adapter ignores timestamps and holds one projection until translation
changes by 0.02 m or rotation by 0.01 rad. Smaller jitter stays within the declared
0.04 m geometric uncertainty and does not change projected snapshot coordinates.
A map epoch change invalidates incompatible locations. Serialized schema v1 can
restore compatible epochs only after an explicit epoch match; legacy payloads are
preserved as untrusted migration provenance, without inventing depth/attributes.

Storage is bounded: 128 entity records, 4096 observations, eight appearance vectors
per entity, 64 support points per occurrence and 512 event records. Exhaustion is
an explicit error requiring archive/new session, not silent evidence eviction.
Original full sensor images are still owned by the existing bounded view store;
temporal observations preserve crop/view provenance, not unlimited full images.

## Frozen appearance component

We use the frozen DINOv2 ViT-S/14 backbone, through Transformers' `Dinov2Model`:

- Official source: https://github.com/facebookresearch/dinov2
- Source revision inspected: `7764ea0f912e53c92e82eb78a2a1631e92725fc8`
- Model: https://huggingface.co/facebook/dinov2-small
- Model revision: `ed25f3a31f01632728cabb09d1542f84ab7b0056`
- `model.safetensors`: 88,249,960 bytes; SHA256
  `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1`
- License verified from the official source LICENSE and model card: Apache-2.0.
  This is the original DINOv2 model, not later separately licensed medical models.
- Runtime: existing Python 3.10 / torch 2.7.1+cu128 / Transformers 4.57.1 environment.
- External checkpoint directory: set `DINO_MODEL_DIRECTORY` to your local
  directory containing the pinned `config.json` and `model.safetensors` files.

No model source/weights are vendored into this repo. Runtime performs no network
access. The worker checks the checkpoint hash and emits normalized 384-D CLS
features under `inference_mode`, with all parameters frozen. The ROS process
imports no Torch. A depth-supported foreground crop (>=128 pixels, >=15% box
coverage, minimum 24 px box side) has background neutralized and is letterboxed
to 224x224. Only admitted crops are encoded; a 256-entry SHA256 cache avoids
repeated calls. Worker timeout defaults to 20 seconds. Clipped/undersized valid
crops and insufficient segmented foreground raise typed `AppearanceUnavailable`;
they leave the descriptor empty and emit `appearance_unavailable`, without
poisoning worker health. Malformed inputs, worker IO/protocol/hash failures and
timeouts remain explicit `appearance_error` events, not absence or successful
matches. Caller shutdown must close its owned `final_appearance` worker.

Configuration adapter keys: `appearance_model_directory`, `appearance_python`,
`appearance_device` (`cpu` or `cuda`), `appearance_timeout_sec`. Empty model path
disables appearance-dependent recovery; it must not be presented as validated ReID.

## Validation scope

`reports/four_features/20261130T130746Z/evidence/appearance_development.json`
contains real CPU inference on 12 independently depth-masked crops from previous
A and C/revised sessions (white chair, black chair, green table). Encoding succeeded
for 12/12; first call including startup was 1.902 s and later calls 0.052–0.055 s.
Across 18 same-instance development pairs, cosine ranged 0.5125–0.9756; only 6/18
passed the deliberately conservative 0.88 threshold. Across 48 different-instance
pairs, max cosine was 0.6737 and 0/48 passed. The 0.88/0.08 thresholds are frozen
before new final-project sessions. These three assets and source sessions are a
**development set only**; the counts do not establish general ReID recall or a
navigation success rate. Appearance abstention is expected under view changes.
New final-project sessions are held out; no held-out visual relocation result is
claimed by these unit tests or development pairs.

Focused tests cover small/far relocation, no blending, occlusion, independent
views, identical appearance ambiguity, mutual-best competition, cannot-link,
missing descriptors, map correction/reset, stale certificates, both-moving
historical relations, legacy migration, active-gallery replacement and sensor
adapter projection/provenance. Synthetic descriptors/coordinates test policy,
not visual recognition. Integrated simulation remains a separate parent-owned
acceptance activity.


## Partial-overlap motion repair (2026-12-01)

A measured surface representative can shift when a camera sees a different part
of the same object. It must not be used as the displacement estimate when testing
a small move. A real 0.25 m table control produced representative differences of
0.42–0.46 m; reciprocal surface correspondences instead measured about 0.245 m.
That failed run is now development/regression evidence, not held-out validation.

`motion_geometry.py` estimates a bounded pure translation from actual paired
support points, without simulator names or coordinates. It considers at most 64
translation hypotheses from at most 64 points per cloud. A hypothesis needs at
least 12 reciprocal matches and 35% of the smaller support, distributed in three
dimensions. Residuals must satisfy the existing 0.04 m uncertainty bound; a
competing displacement with comparable support leaves the result unknown.
Planar or repetitive support, rotation, and insufficient overlap stay unknown.

This test is used only for a new location episode, never for zero-motion identity
association. Small-move acceptance still requires two independent eligible views,
consistent displacements, distributed depth rays through BOTH the old occupied
surface and the previously free new surface, strict DINO 0.88 similarity and
0.08 identity-rival margin, compatible attributes, and no cannot-link conflict.
Insufficient geometry in an earlier view does not veto later evidence; supported
contradictory displacement or high-quality contradictory appearance still vetoes
acceptance. The old occurrence and its representative are frozen on acceptance;
the new location is never averaged into the old one.

The supported translation scope remains greater than 0.12 m and at most 0.60 m,
with at most 0.04 m vertical variation. Larger translations require the existing
independent vacancy checks. These are explicit conservative engineering bounds,
not calibrated confidence intervals or a general physical tracking guarantee.
Real task completion is reported separately in the repair review.


The declared 0.04 m projection uncertainty is now propagated through X/Z and
Y/Z to a pixel footprint. A fixed 3x3 median could put a thin table edge behind
the measured background and falsely suggest departure. A possible retained
surface anywhere in that footprint vetoes free-space evidence. A farther-depth
judgment requires the whole footprint to be valid and farther than the existing
0.12 m depth tolerance. Reciprocal 3-D correspondence, distributed geometry and
all movement thresholds remain separate and unchanged; this is not a larger
motion threshold. Incomplete image footprints and unresolved depth edges remain
unknown. Vacancy and stationary-association adapters use the same ray judgment.

Mutual identity competition now applies measured-attribute, epoch and cannot-link
compatibility to rival hypotheses as well as to the proposed old/new pair. A
measured blue fragment cannot veto a green-table match merely because both
objects have a similar global shape descriptor. Compatible indistinguishable
rivals still block acceptance. The static depth-edge frames used to diagnose
this change are explicitly development regression data.
