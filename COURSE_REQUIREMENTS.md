# Course submission check

Source: the supplied course **Intro.pptx**, slides 47–48 and 51–52. The teaching slides are not redistributed in this source repository.

| Course requirement | Repository coverage / remaining responsibility |
|---|---|
| GitHub code repository (slide 51) | This source repository contains both research branches, required local imports, generation prompts, configuration examples, environment requirements, and execution/validation entry points. |
| Assigned modification (slides 47–48) | G4: uncertainty-based acquisition with a label budget; G2: retrieval/contrast-guided construction and testing of difficult cases. This is an extension combining the originally selected G2 direction with G4, not a claim that the instructor has approved a category change. |
| Compare with the paper baseline (slide 47) | Baseline and modified implementations are included; local FULL100 versus AL70 is a matched data-budget comparison. Local BERT/Qwen, reward models and evaluation questions differ from CMVA's original setup. The code cannot establish an equal-condition reproduction of the paper, and its absolute scores must not be presented as one. |
| Reproducibility, 20% (slide 52) | Source, pinned environment descriptions, input contracts, model revisions, seeds, checks and provenance are supplied. Datasets, model weights, old query ledgers, frozen rollouts and selected-run artifacts must be prepared separately; this is not a one-command clean-machine reproduction bundle. |
| Innovation, 30% (slide 52) | AL-reference-guided synthesis, natural-neighbor contrast, difficulty diagnostics, and gradient-based data selection are implemented. Claims of novelty should be limited to the adaptations and controlled questions, not to inventing AL or gradient alignment. |
| Performance, 20% (slide 52) | Evaluation code reports positive and negative changes. Lack of improvement is an acceptable outcome under the stated course criteria if analyzed; no grade or improvement is guaranteed. |
| Analysis, 30% (slide 52) | Difficulty-transfer diagnostics, individual prediction outputs and paired evaluation support success/failure analysis. The report/presentation must include actual examples and interpretation. |
| Four-page ACL-style report (slide 51) | Separate deliverable, not replaced by this code archive. The supplied slide does not specify whether references count within the four pages. |
| Fifteen-minute presentation (slide 51) | Separate deliverable, not replaced by this repository. |

## Code completeness versus excluded artifacts

All static imports to local Python modules are included. Local prompt/configuration assets and referenced job scripts are included. Some scripts deliberately consume prior experiment outputs; those are external runtime artifacts, not missing Python modules. The dependency and path requirements are documented in README.md. Do not remove integrity checks to force an incomplete run to proceed.

The GitHub code portion is prepared for submission after the source checks pass. A complete course submission still needs the separate report and presentation, and the paper-baseline reproduction limitation must be disclosed accurately.
