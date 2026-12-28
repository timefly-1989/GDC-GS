# Track-Guided View Graph Recovery for Three-View Gaussian Surface Reconstruction

## Guide to the revised evidence

Run these commands from this folder using Python 3.10 or later. They use only the standard library and overwrite derived CSVs. The original scores stay unchanged. All rates in the new summary tables are percentages unless the table header or directory guide indicates fractions.

~~~sh
python -B reproduce.py
python -B check_mechanism.py
python -B graph_groups.py
python -B graph_check.py
python -B extension/summarize.py
python -B pairs/analyze.py
python -B pairs/empty_only.py
python -B multiview/summarize.py
python -B repeats/analyze.py
~~~

- [New paired surface runs](repeats/README.md) covers three DTU objects with three continuation seeds, two triplets on Martine Rock, the separate short timing runs and training-time anchor geometry. It also describes the numerical distance maps. Start with repeats/dtu_means.csv, repeats/dtu_contrasts.csv, repeats/rock_scores.csv and repeats/online_means.csv.
- [All pairs comparison](pairs/README.md) covers the original 24 inputs, shared runs, worker overlap and a frozen geometric diagnostic on all 144 possible directions. A separate calculation restricts intervention to initially empty graphs.
- [View-count and cross-dataset screens](multiview/README.md) documents the 16 DTU view sets and eight Martine view sets, including the six single-object stress inputs. These screens depend on the input images. The calibration-aware crop used for the two Rock reconstructions changes the sparse tracks.
- [Earlier expansion](extension/README.md) preserves the original 88 follow-up runs. References to earlier figure numbers in the archival notes refer to their original release. The revised manuscript and supplement use their own numbering.

The 348 archived scores, 88 earlier follow-ups and 41 current full continuations are disjoint records. The short diagnostic branches and graph screenings do not contribute additional scored mesh runs. Multiple arms and repeated seeds on an object are paired observations. These data do not constitute 477 independent test samples.

## Earlier reproduction guide

The [extension](extension/README.md) adds 88 follow-up runs, a graph survey, controlled depth replay and a six-threshold surface evaluation. Reproduce those statistics separately using `python -B extension/summarize.py`. The rest of this file documents the original R16 and R18 records only.

## Original observations and statistical analysis

## Scope

The data cover 24 low-overlap input triplets from eight DTU development scenes. Each scene contributes three triplets. The current round (R18) produced 120 main reconstructions, 12 control runs and 48 external comparisons. The earlier round (R16) contributed 168 archived scores for the same inputs. The resulting 348 rows describe method–triplet results. The main analyses treat the eight scenes as independent sampling units. The original rounds do not include a held-out test, a high-overlap test or an external-dataset evaluation.

## Reproduction

Run these four commands in the directory containing this file with Python 3.10 or later. All four use the standard library and the distributed files. They perform no training, rendering, mesh extraction or network transfers. The first command reads only `triplet_scores.csv` and overwrites the six summary files listed below it. The remaining commands check the supporting records and regenerate the four tables described under [Graph attribution and mesh diagnostics](#graph-attribution-and-mesh-diagnostics).

```sh
python -B reproduce.py
python -B check_mechanism.py
python -B graph_groups.py
python -B graph_check.py
```

The SHA-256 digest of the distributed input table is `dbb31a9ffb33a50c991788920b5943bf285b2a999e7d4bf01e51b33a46a60364`. Calculations use unrounded values. The last few decimal places of floating-point statistics can vary across Python versions.

| File | Rows | Contents |
| --- | ---: | --- |
| [triplet_scores.csv](triplet_scores.csv) | 348 | One result per unique method and input triplet |
| [method_summary.csv](method_summary.csv) | 16 | Scene-weighted means, within-scene P90 and pooled upper-tail mean |
| [scene_effects.csv](scene_effects.csv) | 8 | All five main variants and six paired differences by scene, including the measurements in Appendix C |
| [paired_effects.csv](paired_effects.csv) | 377 | The 29 directed contrasts in the source report, each evaluated for 13 outcomes |
| [interaction.csv](interaction.csv) | 12 | Change in the effect of full-step correction when camera adjacency expands |
| [leave_one_scene_out.csv](leave_one_scene_out.csv) | 48 | Six contrasts recomputed after omitting each of the eight scenes in turn |
| [diagnostics.csv](diagnostics.csv) | 45 | Five overlapping subsets, three mesh treatments and three current-round methods |

All CSV files use UTF-8, decimal points and comma separators. Empty fields denote inapplicable quantities. For example, a pooled tail statistic has no additive scene-level effect to use in the sign tests.

## Methods and experimental roles

| Method ID | Configuration |
| --- | --- |
| `native` | Contemporaneous DP-GS baseline |
| `bounded` | Original camera graph, half of each accepted correction |
| `corr` | Original camera graph, full accepted correction |
| `graph_native` | Expanded camera graph, unchanged propagation targets |
| `graph_corr` | GDC-GS, expanded camera graph and full accepted correction |
| `native_repeat` | Repeat of the contemporaneous baseline on six selected triplets from five scenes |
| `zero` | Run the matcher and force every correction to zero on those six triplets |
| `uforecon` | UFORecon inference with the arbitrary-view checkpoint and CPU TSDF fusion |
| `sparse2dgs` | Sparse2DGS with CLMVSNet and 30,000 optimization steps |
| `r16_native` | Earlier DP-GS baseline |
| `r16_reduced` | Uniformly halve the propagation loss |
| `r16_fixed_filter` | Filter by a fixed relative depth residual |
| `r16_fixed_route` | Route candidates using a fixed depth tolerance |
| `r16_calibrated` | Route candidates using calibrated intervals |
| `r16_calibrated_space` | Calibrated routing with a one-sided free-space penalty |
| `r16_conservative` | Conservative routing without the extra free-space loss |

The R18 DP-GS variants resume the same 3,000-step checkpoint per triplet and run to step 10,000. Both fitted coefficients reached the upper limit of one on the 12 calibration scenes. These runs therefore cannot isolate a benefit of bin-dependent step sizes. Expanding the graph also changes neighbor sampling and the upstream multiview loss. The direct contrast for adding correction to the expanded graph is `graph_corr` minus `graph_native`. The interaction subtracts `corr` minus `native` from this contrast, with pairing retained within scenes.

The R18 manifest designates `graph_corr` against `native` as the development comparison. The geometry criterion requires a lower mean CD20 in at least six scenes and a decrease of at most one percentage point in each of overall and single-view 1 mm recall. This is an internal development criterion. The same scenes informed earlier development, and no independent preregistration or confirmatory evaluation is claimed. The original-graph and expanded-graph correction contrasts were specified in the development plan. Other method contrasts are secondary, historical, cross-round, external or control diagnostics.

The original-edge stratification, four-component sensitivity analysis, interaction estimate, exact tests and leave-one-scene-out analysis are post hoc. The raw mesh check is diagnostic throughout. The primary table retains the registered mesh treatment even for failures. No per-triplet choice among mesh treatments enters the primary comparison.

## Data dictionary

- `scene` and `triplet` identify the DTU scan and the three one-based rectified camera numbers. Each `camera_*` field gives one of those numbers. `round_id`, `method` and `arm_type` distinguish the runs.
- `score_sha256` identifies the original score JSON. The earlier archive records this digest alongside its embedded JSON objects. `state` is either `scored` or `empty_penalty`. Two earlier results on `scan074_17_40_45` have no visible predicted points after component filtering. Both receive 20 mm for each distance and zero for rates.
- `original_edges` and `expanded_edges` count distinct undirected camera links for the input. They describe the available graph alternatives even on rows for methods that do not use those graphs. `external_training_list_overlap` equals one when the scan occurs in the corresponding repository's training list. UFORecon overlaps eight of eight development scenes and the CLMVSNet list overlaps five. The lists alone cannot establish which images trained the actual checkpoints.
- `prediction_points` and `reference_points` are visible point counts. `single_view_reference_points` and `coview_reference_points` partition the latter by visibility in exactly one or at least two input cameras. The scorer uses a 0.5 mm reference voxel size, area-weighted prediction samples, the DTU observation mask and separate front-depth visibility tests with 2 mm tolerance.
- `accuracy_cd20_mm` is the mean prediction-to-reference nearest-neighbor distance. `completeness_cd20_mm` measures the reverse direction. Distances are capped individually at 20 mm. `cd20_mm` averages the two directions. `full_region_cd20_mm` drops the visibility restriction while retaining the same cap. The original DP-GS protocol uses a different treatment of large distances.
- Precision, recall and F1 are proportions between zero and one at the stated threshold. The single-view and coview recall columns restrict the denominator to the relevant reference points. The scorer computes F1 separately for each triplet before any averaging.
- `raw_*` and `four_*` give diagnostic CD20 and recall before component filtering and under the fourth-largest-component threshold, respectively. The latter uses a floor of 50 triangles, retains ties and uses the smallest component if fewer than four exist. These two checks cover 300 DP-GS-family results. They add no training runs.
- `continuation_seconds` and `peak_reserved_bytes` describe the R18 DP-GS training continuation and its peak reserved PyTorch memory. They exclude initialization and mesh extraction. These numbers do not establish an end-to-end runtime comparison.

## Statistical conventions

1. Each contrast uses the common triplets of the two methods. Average within each scene, then give each scene equal weight. Compute the within-scene 90th percentile by linear interpolation before averaging across scenes. With three ordered distances this is 0.2 times the middle distance plus 0.8 times the maximum. The pooled CVaR90 integrates the largest 10% of scene-weighted probability mass, including the required fraction of the boundary observation. For 24 balanced triplets it averages the worst two distances and 0.4 of the third worst with a divisor of 2.4.
2. All paired effects are method minus reference. A negative distance difference and a positive rate difference favor the method. Means retain their input units. Differences and intervals for rates are in **percentage points**, identified by `difference_unit` or a `_pp` suffix. Relative distance reductions use 100 times one minus the ratio of the two aggregate estimates.
3. Draw 10,000 bootstrap samples with replacement from the ascending scene IDs using Python's `random.Random(20261217)`. Apply each draw to both methods and keep all triplets within each sampled scene. Recompute each statistic, including the pooled tail mean and relative reduction, and use the linearly interpolated 2.5th and 97.5th percentiles. These intervals describe sampling variation over this small set of scenes. They exclude additional training-run uncertainty.
4. The two-sided exact sign test conditions on the number of nonzero paired scene effects. Under independent, equiprobable signs, double the smaller binomial tail and cap the result at one. The two-sided sign-flip test enumerates all sign assignments to the paired effects and compares the absolute sum against the observed absolute sum, counting ties within a numerical tolerance of 1e−12 on the sum. This test assumes joint invariance to independent sign flips under the null. Eight scenes yield 256 assignments. Neither calculation treats triplets, points or pixels as independent replicates.
5. The sign and sign-flip tests answer different questions and the percentile interval does not invert either test. All p-values and intervals are exploratory and unadjusted for multiple outcomes and contrasts. Omitting one scene is an influence check on existing results, without fitting a new model. The subgroup rows in `diagnostics.csv` use equal **triplet** weights to decompose the 24-triplet mean. The nonempty original graph subset combines the expanded nonempty and unchanged subsets in these data.

## Optional audit against the source archive

The distributed table is sufficient for the statistical analysis. With the original R18 results directory and consolidated R16 evidence available locally, the following commands re-extract the input table and check the analysis against the original report.

```sh
python -B extract_scores.py --snapshot PATH_TO_R18 --evidence PATH_TO_R16_EVIDENCE_JSON
python -B reproduce.py --verify-report PATH_TO_R18/report.json
```

The extractor checks all file digests listed in `completion.json`, reads 180 individual `visible_score.json` files and 168 archived score records, cross-checks the 11 core fields of each against `pairs.csv`, and links the mesh diagnostics. It writes `triplet_scores.csv` and two additional excerpts from `manifest.json` and `clusters.json` respectively, `r18_inputs.csv` and `scan050_components.csv`. The report audit compares all reproduced method means, paired differences and available archived intervals. Original image and mesh files are unnecessary for these two checks.

## Supporting measurements

Run `python -B check_mechanism.py` in this directory for an independent check of the graph counts, calibration coefficients, event frequencies, timing, image fit and offline replay. This script uses the Python standard library and reads the following additional records.

| File | Description |
|---|---|
| [r18_inputs.csv](r18_inputs.csv) | 24 triplet records from the R18 manifest. The DP-GS continuations share the indicated initialization, step-3,000 checkpoint and cache within each triplet. The manifest distinguishes the seed argument (22) from the seed after the safe-state routine (0). These are two stages of a single setting. The SHA-256 digests identify files held in the archive. |
| [camera_pairs.csv](camera_pairs.csv) | 72 undirected image pairs. Each row records the triplet overlap, image IDs, initial and final membership, track counts, occupied cells and ordering score. The triplet overlap repeats for all three pairs. |
| [training_runs.csv](training_runs.csv) | 132 DP-GS family continuation runs. Times are seconds and peak reserved GPU memory is in bytes. Fields left blank were not recorded for that run. Zero indicates a measured count of zero. Target counts aggregate events across iterations. The final column is the SHA-256 digest of the source training receipt. |
| [training_psnr.csv](training_psnr.csv) | 144 rows from the paired DP-GS and GDC-GS runs. Each value uses every channel of the 8-bit input and rendered RGB image saved for that camera at iteration 10,000. Repeated camera IDs in different triplets remain separate observations. |
| [calibration_moments.json](calibration_moments.json) | Weighted calibration data on 12 objects. Ep2, Em2 and Epm are the second moment of the original error, the second moment of the proposed error and the mixed moment, respectively, in squared millimeters. The lower bin includes a correlation sum of 1.7. |
| [replay_metrics.json](replay_metrics.json) | Scene-level absolute errors in millimeters and changes in squared error in square millimeters. Both replay step sizes used the expanded camera graph at the shared checkpoint. |

The raw geometry and images remain with their respective data providers or the project archive. The included tables suffice to reproduce the numerical summaries. In the main results, the displayed reduction in an error equals the negative of the corresponding method-minus-reference difference. Confidence bounds for a reduction use the negated upper and lower endpoints in that order.

## Graph attribution and mesh diagnostics

The following files support Tables 5 and 7 and Figure 6. The exploratory groups use equal triplet weights. The paired inference in Table 6 uses scenes and the estimates in `paired_effects.csv` and `leave_one_scene_out.csv`.

| File | Generated by | Interpretation |
| --- | --- | --- |
| [graph_groups.csv](graph_groups.csv) | `graph_groups.py` | Three observed strata, the pool of initially nonempty graphs and the overall sample. Each reduction is DP-GS minus GDC-GS in mm. The contribution multiplies the primary reduction by the group's fraction of all 24 triplets. |
| [graph_strata.csv](graph_strata.csv) | `graph_check.py` | All four strata, including the unobserved case of a graph that stays empty. The two overlap extrema and the median refer to triplets. The edge counts use undirected pairs and the isolates count camera instances. Scene membership can overlap across strata. |
| [R18_graph_check.csv](R18_graph_check.csv) | `graph_check.py` | Eight rules applied to the 47 missing camera pairs. Counts of extra and removed pairs and lists of changed triplets use the recorded expanded graph as the reference. |
| [extraction_cost.csv](extraction_cost.csv) | `graph_check.py` | Five R18 methods with 24 triplets each. CD20 in mm before component selection, under the primary rule and at the fourth-largest threshold. Time and peak reserved memory summaries include sample standard deviations across the 24 continuations. |

The first row of `R18_graph_check.csv` requires at least 12 shared tracks with finite 3D coordinates, positive depth and a complete 9 × 9 patch in both images (`interior_tracks`). The second row counts tracks after reprojection, angle and texture screening (`qualified_tracks`) without a cell requirement. The fourth row uses the implemented threshold of 12 qualified tracks and three occupied cells in each image. These three rules add the same 21 undirected pairs across all 24 triplets. A zero count threshold coupled with zero minimum occupancy yields the complete graph. Every rule retains all 25 original pairs. The table only evaluates edge membership. R18 contains no separate training runs for these alternative rules or for varying the two supervision paths independently.

In `graph_strata.csv`, recovery means that an initially empty graph acquired a pair. The columns ending in `_runs_with_calls` count runs with at least one call to the propagation loss. The columns ending in `_runs_with_targets` require at least one finite target above 0.01 m inside the final mask. Only the correction variants logged those target counts. All three initially empty graphs gained a pair. For each of them, `corr` recorded zero calls, while `graph_native` and `graph_corr` each recorded 6,000. Each of those three `graph_corr` runs also had eligible target events. The `native` receipts have no call counter. An empty stratum has zero runs and undefined performance means.

[scan050_components.csv](scan050_components.csv) lists the four components with the most triangles on the raw DP-GS and GDC-GS meshes for scan 050 (04/43/46). Each row gives the triangle count and area in square meters. The mesh totals, thresholds and hashes repeat for each rank within a method. The primary cutoff is the largest count with a minimum of 50. The fourth-largest cutoff retained four components for each method here. The raw mesh digests link the component ranks to the geometry checks below. Component sizes alone do not identify which object a component depicts.

[figure7_distances.csv](figure7_distances.csv) retains its original filename and supports Figure 8 in the revised paper. It records eight geometry checks on scan 061 (24/29/39) and scan 050 (04/43/46). Each row identifies a mesh by SHA-256. We reran the visible-surface sampler with seed 20261216 on both methods before and after filtering. The forward mean measures surface to scan and the reverse mean measures scan to surface. Both are clipped at 20 mm. Their average gives CD20. The plots project sampled points into the indicated camera, and each mean uses the full triplet. Training PSNR is a per-camera measurement. Recreating the projections requires the original archive and the corresponding camera caches. These assets are outside this statistical supplement.
