# Paired comparison with a complete view graph

Run `python -B analyze.py` from this directory inside the statistical supplement. A separately stored copy takes the supplement root as its sole argument. Python 3.10 or later is sufficient. The script reads `anchor_directions.csv`, `clock_records.csv` and the parent supplement's original score, camera, clock, input-hash and extension records. All other CSVs in this directory are derived.

## Meshes and recorded costs

The four policies are DP-GS (`native`), Graph only (`graph_native`), All pairs without depth correction (`complete`) and GDC-GS (`graph_corr`). The 96 entries in `case_scores.csv` correspond to 88 distinct development continuations across R18 and R19. These include 72 previously reported R18 runs and 16 R19 complete-graph runs. The eight inputs with identical selected and complete graphs reuse the Graph only result for All pairs, including its time. These are structural ties. The GDC-GS arm retains its own run on every input.

- `summary.csv` averages over inputs. Precision, recall and F1 are percentages. Errors are in mm. The primary mesh retains the largest connected component. Raw CD20 retains all components. Edges are undirected counts summed over inputs. Calls count invocations of the instrumented propagation loss. The native arm lacked the counter.
- `contrasts.csv` orients differences so that positive values favor the named method over its reference. Each input receives equal weight in the input mean. The scene mean first averages within each object. The full development panel has three inputs per scene. Its two means coincide. The unequal subgroups report both.
- `empty` and `nonempty` describe the initial graph. The `different` and `same` groups compare the selected graph with All pairs. The 16 different inputs isolate changes in graph policy when comparing Graph only and All pairs. GDC-GS also changes the correction rule. The eight same inputs isolate correction on an already complete selected graph.
- The timer wraps execution of the training program from the shared step-3,000 checkpoint through step 10,000, including setup within that program, final saving and CUDA synchronization. It excludes the original warm-up, external graph construction, meshing and scoring. `peak_reserved_GiB` uses the PyTorch peak reservation. Neither measure describes the full pipeline.
- `clock_records.csv` retains 268 worker windows to audit scheduling, with times and receipt hashes for the 88 relevant continuations. Every separately run All pairs worker overlapped another recorded worker assigned to the same GPU. None of the 72 corresponding R18 workers did. Worker-window overlap does not measure simultaneous GPU utilization. The measured medians cannot establish intrinsic speed differences. No timing p-values are reported.

## Frozen anchor geometry

The audit covers all 144 directed pairs in the 24 triplets, including excluded directions. At step 3,000 the cache stores a confidence map for each potential neighbor. An anchor is a source pixel with pair confidence strictly above 0.6. We enumerate all such pixels before normal-guided propagation and depth correction. The train-time procedure samples a neighbor when available. It need not use every enumerated pixel. The same pixel paired with two target cameras yields two events.

Using the original DTU observation mask and plane filter, we project the unvoxelized reference cloud with the cached camera calibration. We round to the nearest pixel and retain the nearest positive depth. For each anchor, we backproject the same source pixel with its rendered axial depth and its front reference depth, then project both points into the target camera. We measure their Euclidean image displacement at the cache resolution of 760 × 560. Visibility requires a positive source reference depth, an in-frame target reference projection with positive depth, and agreement within 2 mm between its axial depth and the target front depth at the nearest pixel. The main outlier threshold is strictly greater than 2 pixels. The tables vary both thresholds over 1, 2 and 5 in their respective units.

This diagnostic quantifies potential alignment error at a frozen checkpoint. Calibration error, sparse reference coverage and rendering error can all affect it. It cannot identify individual false feature matches or the training-time mismatch rate. The two selected-graph arms share these pre-correction events.

- `anchor_directions.csv` gives counts by ordered source and target. `source_ref` and `target_ref` record progressive reference coverage before the visibility check. `visible_2mm` is the denominator and `bad_2px_2mm` the numerator of the main diagnostic.
- `anchor_case.csv` and `anchor_summary.csv` aggregate the original, selected and complete graphs. The disjoint sets `native`, `added` and `complete_only` partition the complete graph. Percentages beginning with `over_` pool events. The input mean gives equal weight to inputs with a defined rate. A blank rate denotes zero labeled events, including the three initial empty graphs.
- `anchor_contrasts.csv` uses equal input weights for paired comparisons on the selected and complete graphs. Both have labels on all 24 inputs. Positive differences indicate a lower outlier rate on the selected graph. Pixel events are never treated as independent replicates.

## Uncertainty and interpretation

For development-wide mesh and anchor comparisons we resample eight paired scene means 10,000 times with replacement using Python seed 20261217. The 95% intervals use linearly interpolated percentiles. The two-sided sign-flip test enumerates all 256 sign assignments with a tie tolerance of 1e-12 on the absolute sum. It assumes invariance to independent scene-level sign flips under the null. All inferences are exploratory and unadjusted for multiple analyses. They exclude run-to-run variability.

The selected graph had fewer misaligned eligible anchors, with a 0.84 percentage-point reduction in the mean input rate. On the 16 inputs where the graphs differed, All pairs had lower mean CD20 than either selected-graph arm. The geometric diagnostic alone does not establish a surface-quality advantage.

## Optional source regeneration

With access to the original project archive, run `python -B audit_anchors.py PROJECT_ROOT` using NumPy, SciPy and plyfile. The script requires the R18 manifest and adjacency, R16 validation caches, original project scripts and DTU references. It checks all cache files against the manifest. Run `python -B extract_clocks.py R18_VALIDATION_MATRIX R19_SCORES` to rebuild the clock records from archived worker states and training receipts. Then rerun the analysis. No images, point clouds or neural checkpoints are redistributed here.


## Optional fallback calculation

Run `python -B empty_only.py` after the paired analysis. This recombines triplet scores, selecting a fixed alternative only for originally edgeless inputs. It does not perform new training. The small development stratum was identified post hoc.
