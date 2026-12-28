# GDC-GS

**Track-Guided View Graph Recovery for Three-View Gaussian Surface Reconstruction**

[Experimental data](supplement/triplet_scores.csv) · [Reproduction guide](supplement/README.md) · [Graph recovery](scripts/r18/adjacency.py) · [Depth correction](scripts/r18/matcher.py) · [中文实验报告](results/report.md)

GDC-GS uses sparse feature tracks to recover camera pairs that a pose-based view graph missed. The experiments compare this intervention alone, its combination with bounded depth correction, and an all-pairs graph on low-overlap inputs.

## Verify the results

From the repository root, run the following command with Python 3.10 or later. Verification uses only the standard library and runs offline on a CPU.

```sh
python -B verify.py
```

The verifier checks [SHA-256 digests](SHA256SUMS.txt), matches the individual scores to the CSV rows and reruns nine analyses in a temporary directory. It compares the original development estimates and intervals with the [archived report](results/report.json). It also flags any byte differences in the regenerated files. Small floating-point differences can occur across Python versions. The release was checked with Python 3.12.

## Which records count as runs?

| Records | Scope | Start here |
| --- | --- | --- |
| 348 | R16 and R18, 24 triplets on eight DTU development objects | [Scores](supplement/triplet_scores.csv) · [Method means](supplement/method_summary.csv) · [Paired effects](supplement/paired_effects.csv) |
| 88 | R19, additional graph policies, controls, seeds and overlap strata | [Scores](supplement/extension/r19_scores.csv) · [Design](supplement/extension/README.md) |
| 41 | R20, 33 DTU continuations and 8 Martine Rock continuations | [DTU](supplement/repeats/dtu_scores.csv) · [Rock](supplement/repeats/rock_scores.csv) · [Run and timing notes](supplement/repeats/README.md) |

These 477 records share objects, inputs and initializations. The main paired analysis uses the eight development objects as sampling units. The [all-pairs comparison](supplement/pairs/README.md) reuses runs when two graph policies coincide. The [multi-view screens](supplement/multiview/README.md) and short timing runs are separate diagnostics.

## Development results

The [paired comparison](supplement/pairs/summary.csv) covers the same 24 DTU triplets for all four policies. CD20 is the symmetric surface distance truncated at 20 mm. Lower CD20 and higher F1 indicate better agreement with the visible reference surface.

| Policy | CD20 (mm) ↓ | F1 at 1 mm ↑ |
| --- | ---: | ---: |
| DP-GS | 6.251 | 43.57% |
| Graph recovery only | 5.643 | 47.84% |
| All pairs without correction | 5.569 | 48.67% |
| GDC-GS | 5.532 | 48.55% |

GDC-GS had the lowest mean CD20 among these four policies. All pairs had the highest mean F1. The scene-bootstrap intervals for both GDC-GS versus DP-GS differences include zero. See the [scene effects](supplement/scene_effects.csv) for variation across objects.

## Source records and implementation

- [Score records](results/score_records.zip) contains 436 original R16–R19 score files and 388 corresponding pre-filtering evaluations. Entries use `ROUND/TRIPLET/METHOD/visible_score.json` and `raw_score.json`. R19 method folders include the seed. The 48 external comparisons used different mesh pipelines and have no paired raw evaluation here.
- The R20 [DTU](supplement/repeats/dtu/runs/) and [Rock](supplement/repeats/rock/runs/) JSON files store both sets of measurements. [Distance maps](supplement/repeats/coverage/) use micrometers and reserve 65535 for empty pixels.
- The [camera graphs](results/adjacency.json), [calibration](results/calibration.json), [training diagnostics](results/diagnostics.json), [mesh audit](results/post_audit.md) and [component study](results/clusters.md) support the development analysis.
- [Training integration](scripts/r18/train_arm.py), [graph construction](scripts/r18/adjacency.py), [patch matching](scripts/r18/matcher.py) and [mesh scoring](scripts/score_dtu_visible_mesh.py) preserve the original research scripts. The [software record](results/software.json) lists the training environment, upstream revisions and recorded script digests. Follow-up code lives in [extension](supplement/extension/code/) and [repeats](supplement/repeats/code/).

Full GPU retraining requires separately obtained DTU and Martine inputs, upstream implementations, model weights, calibration caches and warm-up checkpoints. See the [reconstruction notes](supplement/repeats/README.md#optional-regeneration-on-the-original-research-environment) for the original directory layout. This release distributes the measurements and analysis code without the third-party datasets or server environment.

## 中文说明

本仓库整理了低重叠三视图稳定表面重建实验的数据、代码和复核记录。可先查看[中文实验报告](results/report.md)、[逐组评分](supplement/triplet_scores.csv)和[多次运行结果](supplement/repeats/dtu_means.csv)。在仓库根目录运行 `python -B verify.py` 即可离线核验。程序在临时目录重算统计表，保留原始文件。477 条记录包含同一物体上的多种方法和随机种子，统计时需要考虑配对关系。完整训练另需原始数据、上游代码、权重和 GPU 环境。
