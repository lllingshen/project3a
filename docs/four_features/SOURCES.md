# Sources, versions and licenses

Checked on 2026-11-30. Exact repository metadata and primary license URLs are
stored in the archived development record
`reports/four_features/20261130T130746Z/evidence/source_provenance.json` (not
shipped in the public repository).
An inspected reference revision is not an assertion that its code was imported.
No research repository was copied wholesale into this feature worktree. Model
LocateAnything and DINOv2 weights remain outside the repository. The optional
baseline detector retains its original 5.4 MB course checkpoint.

## Inherited implementation and actual model dependencies

| Component | Exact source / artifact | Use and license |
|---|---|---|
| Existing Project3A | [project3a](https://github.com/lllingshen/project3a); local integrated base `023b1db1e08355ecae7f4232fb115767d6aec4c7` | Existing exploration, RGB-D localization, memory/gallery, coordinator, safe approach and Nav2 integration. Root code license is MIT; bundled simulator models retain their own notices. The published main `0fdc2212ac61526bed72c42bf2bd4cbe246d4d83` is not this integrated base. |
| YiYuchen | [audited source at 184eaac](https://github.com/YiyuchenHu/TurtleBot3-semantic-navigation/tree/184eaacb9bbc644909e4b9798fb442f344865193); [MIT license](https://github.com/YiyuchenHu/TurtleBot3-semantic-navigation/blob/184eaacb9bbc644909e4b9798fb442f344865193/LICENSE) | The base integration adapts the retained-request behavior: explore, stop/idle, retry after relevant evidence and finish within budgets. It does not replace our perception/memory with the full upstream stack. Copyright © 2026 Yiyuchen Hu; retain attribution and the upstream MIT notice with reused substantial portions. |
| LocateAnything implementation | [NVlabs/Eagle/Embodied](https://github.com/NVlabs/Eagle/tree/8442db3b79f7fd2357e468e6eecdd9b6a82049ff/Embodied), Git `8442db3b79f7fd2357e468e6eecdd9b6a82049ff`; [source license](https://github.com/NVlabs/Eagle/blob/8442db3b79f7fd2357e468e6eecdd9b6a82049ff/LICENSE) | Existing real LA inference environment. Eagle source is Apache-2.0; this does not make its model weights Apache-2.0. No LA model retraining or new language-planner dependency. |
| LocateAnything-3B checkpoint | [nvidia/LocateAnything-3B](https://huggingface.co/nvidia/LocateAnything-3B/tree/c32291ca5e996f5a7a485845b4f57a233936bba0), revision `c32291ca5e996f5a7a485845b4f57a233936bba0`; [checkpoint license](https://huggingface.co/nvidia/LocateAnything-3B/blob/c32291ca5e996f5a7a485845b4f57a233936bba0/LICENSE) | The existing local snapshot's Hugging Face download metadata identifies this revision for README, config and weight index. Model license is **NVIDIA License**, not the Eagle code license. Local config/index/README/license hashes are recorded; this task did not re-download or independently hash every large weight shard. |
| DINOv2 appearance | [facebook/dinov2-small](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056), revision `ed25f3a31f01632728cabb09d1542f84ab7b0056`; [model card](https://huggingface.co/facebook/dinov2-small/blob/ed25f3a31f01632728cabb09d1542f84ab7b0056/README.md) | Actual reused frozen ViT-S/14 weights, loaded through existing Transformers 4.57.1 `Dinov2Model`. Model card states Apache-2.0. The source implementation was inspected at [7764ea0](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8), not vendored or imported through Torch Hub. |

DINO `model.safetensors` is 88,249,960 bytes, SHA256
`ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1`.
The worker checks the artifact, freezes parameters and returns normalized 384-D
CLS features from depth-masked crops. The original-model
[source license](https://github.com/facebookresearch/dinov2/blob/7764ea0f912e53c92e82eb78a2a1631e92725fc8/LICENSE)
and the pinned model card were checked directly. GitHub's license API returned
NOASSERTION for that source file; its text contains Apache License 2.0. We do not
extend this license statement to separately released medical model variants.

Configure your own external model paths with these environment variables:

```text
LOCATEANYTHING_EAGLE=/path/to/Eagle
LOCATEANYTHING_MODEL=/path/to/LocateAnything-3B
LOCATEANYTHING_PYTHON=/path/to/model-environment/bin/python
DINO_MODEL_DIRECTORY=/path/to/dinov2-small-ed25f3a
```

## Methodological references; no source imported

| Reference and inspected repository revision | Primary source and verified repository license | What informed this implementation / what was not reproduced |
|---|---|---|
| ConceptGraphs `93277a02bd89171f8121e84203121cf7af9ebb5d` | [project](https://concept-graphs.github.io/), [repository](https://github.com/concept-graphs/concept-graphs/tree/93277a02bd89171f8121e84203121cf7af9ebb5d), [MIT](https://github.com/concept-graphs/concept-graphs/blob/93277a02bd89171f8121e84203121cf7af9ebb5d/LICENSE) | Object-centered multi-view memory and explicit relationships. We keep Project3A's detector/localizer and bounded records; no ConceptGraphs reconstruction or benchmark reproduction. |
| VLMaps `58060f97239074338ab419a2090d43fa752d724d` | [project](https://vlmaps.github.io/), [repository](https://github.com/vlmaps/vlmaps/tree/58060f97239074338ab419a2090d43fa752d724d), [MIT](https://github.com/vlmaps/vlmaps/blob/58060f97239074338ab419a2090d43fa752d724d/LICENSE) | Separate language-grounded semantic references from geometric navigation. We did not implement its dense visual-language map. |
| L3MVN `204250c26060f32e3fb4a3dbba196d2e97fcfc82` | [paper](https://arxiv.org/abs/2304.05501), [repository](https://github.com/ybgdgh/L3MVN/tree/204250c26060f32e3fb4a3dbba196d2e97fcfc82). No license file found in the inspected repository tree; GitHub license metadata is absent. | Semantic context motivating frontier choice. Our score is a documented engineering heuristic, not its LLM/Habitat pipeline or a reproduced equation. No code copied, so no license grant is assumed. |
| Khronos `63faadde6ed92220e78fb2f6ca86dcc54bb5cf9e` | [paper v2](https://arxiv.org/html/2402.13817v2), [repository](https://github.com/MIT-SPARK/Khronos/tree/63faadde6ed92220e78fb2f6ca86dcc54bb5cf9e), [BSD-3-Clause](https://github.com/MIT-SPARK/Khronos/blob/63faadde6ed92220e78fb2f6ca86dcc54bb5cf9e/LICENSE) | Visibility-aware persistence/change and temporal records. The paper explicitly limits geometric association of moved fragments; it does not supply our appearance ReID. Our support-ray rule is a small independently implemented test. |
| KnowNo `d726dacd9a94e2aef5554e51f5e5de0ae5d97149` (google-research monorepo) | [project](https://robot-help.github.io/), [CoRL paper](https://proceedings.mlr.press/v229/ren23a.html), [language_model_uncertainty source](https://github.com/google-research/google-research/tree/d726dacd9a94e2aef5554e51f5e5de0ae5d97149/language_model_uncertainty), [Apache-2.0](https://github.com/google-research/google-research/blob/d726dacd9a94e2aef5554e51f5e5de0ae5d97149/LICENSE) | Candidate ambiguity and useful clarification. Our typed evidence policy does not implement conformal prediction, calibrated confidence, coverage guarantees or a 95% success guarantee. |

The DINOv2 [paper](https://arxiv.org/abs/2304.07193) motivates reusable appearance
features. Cosine similarity is not a probability or proof of identity. The actual
association additionally requires independent observations, conservative margins,
cannot-link constraints and old-support vacancy; development results and limits
are documented in `TEMPORAL_MEMORY.md`.
