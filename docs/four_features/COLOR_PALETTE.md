# RGB-D color evidence: development calibration

This development note records the November 30 calibration. Its `reports/` paths
refer to archived local evidence and are not public-clone dependencies. The
implemented verifier and regression tests are included under `src/` and `tests/`.

The finite vocabulary is white, black, purple, green, blue, red and yellow. The runtime verifier receives source pixels, aligned metric depth, a detection box and the depth localizer's measured surface seeds. It does not receive requested color words, scene model names, material labels or simulator ground truth.

The source box is eroded; only depth-consistent connected components reached from measured surface seeds survive. At least 64 pixels and 10% box coverage are required. Color fractions are measured on this supported surface, with a 0.20 margin over the runner-up. Whole-surface support requires 60%. A colored part such as a table top may instead qualify if it covers at least 30% of the measured surface, at least 85% of its chromatic pixels share the color, and one connected color component covers at least 18% of the surface. Neutral legs therefore do not erase a visibly green tabletop; a small colored patch cannot determine the object color.

The frozen `rgbd-palette-v2-dev-20261130` thresholds use HSV saturation >=0.40 and value >=0.18 for chromatic colors; light neutral white requires saturation <=0.22 and value >=0.46; black requires value <=0.23 outside the chromatic mask. OpenCV hue intervals are red [0,12) or [165,180], yellow [20,35), green [35,90), blue [95,125), purple [125,165). Gaps, mixed surfaces, inadequate depth and conflicting supported observations yield UNKNOWN. These thresholds are exposure-specific engineering rules, not calibrated probabilities or illumination-invariant reflectance estimates. A neutral gray surface brighter than the white threshold is an unresolved real-world limitation.

Calibration used only the earlier audit's A and C/revised source RGB-D images. All 19 source crops and admitted masks were visually inspected: 10 light neutral chair views, 5 green tabletop views with neutral legs, and 4 black-chair views. The original threshold classified the shaded light chair and dark green tabletop as UNKNOWN. Their measured distributions motivated the lower brightness floor and substantial-colored-part rule. The resulting 19/19 development classification is a fit check, not held-out accuracy. Purple, blue, red and yellow have synthetic checks only at this stage. New final-profile runtime observations remain held out and must be reported separately.

Reproduce from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 reports/four_features/20261130T130746Z/tools/calibrate_palette.py
PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -m pytest -q tests/test_color_evidence.py
```

The script accepts `--source-root` for the archived audit directory and `--output-dir` for generated evidence. `palette_development.json` retains exact image paths/hashes, measured HSV quantiles, all rules, per-view output and split limitations. `palette_development_masks.png` juxtaposes the source crop and admitted surface mask. Sixteen synthetic checks include all seven colors, development shadow levels, neutral legs, mixed hues, small patches, gray abstention, contradictory observations, invalid depth, and colored/white background rejection by depth. No detector prompt or model weight was changed; the explicit palette-verifier thresholds above are the calibrated change.
