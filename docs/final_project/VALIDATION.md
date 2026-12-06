# Final-project validation

The published four-feature implementation uses the validated source snapshot
`c8002e4edd2d6072c26ad618cd8bc0133904b3cf`. Its `src/`, `tests/`, and `scripts/`
files are unchanged in the publication integration. The public commit is new
because it also preserves the existing Demo page and other public documents,
and adds portable instructions and this evidence summary.

## Saved validation from December 1, 2026

The original clean-source regression recorded **1,951 passed and 7 skipped**
Python tests and **11 passed** CTest checks (9 functional tests and 2 static
checks). The original [manifest](final_regression_manifest.json) records the
source commit, commands, log hashes, and elapsed time. Its archived build path
identifies the original run; it is not a required path on another machine.

- [Original Python test log](final_pytest_c8002e4.log)
- [Original CTest log](final_ctest_c8002e4.log)

## Fresh publication check on December 6, 2026

An isolated checkout integrated the same implementation with public branch
`9664f91f7faf45df38bc7d2ee83312b1d8646413`. Validation then produced:

| Check | Result |
|---|---|
| Clean ROS 2 build | All 9 packages built in 22.5 seconds |
| Full Python regression suite | 1,951 passed, 7 skipped in 10.09 seconds |
| CTest | All 11 checks passed in 0.97 seconds |
| Implementation equality | `src/`, `tests/`, and `scripts/` match `c8002e4` |
| Existing public material | Demo page, earlier demo media, report directory, Docker files, and license preserved during code integration |

The [publication manifest](publication_validation_20261206.json) records commands
and SHA-256 hashes. See the [build summary](fresh_build_summary_20261206.txt),
[Python log](fresh_pytest_20261206.log), and [CTest log](fresh_ctest_20261206.log).
The live relay smoke test was disabled. Two C++ tests initially could not write
their logs in the filesystem sandbox; the successful retry used a writable
validation directory and isolated ROS domain 231. No robot or Gazebo simulation
was launched by this validation job.

## What these checks establish

Automated tests check task parsing, evidence and identity rules, relation
selection, bounded search, task ownership, clarification, and navigation
protocols. They do not represent thousands of successful robot journeys.
The separate [Demo page](../demo.md) contains the actual recorded simulation
examples. A successful semantic task requires a matching target, fresh stationary
RGB-D arrival evidence, and confirmed navigation idle; a Nav2 success message
alone is insufficient. Prepared examples are not a general reliability study.
