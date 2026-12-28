# Paired reconstruction runs and diagnostic branches

Run `python -B analyze.py` with Python 3.10 or later. It uses the standard library. The script checks source traces, graph identities, shared checkpoint digests, seed labels and mesh score identities before writing the CSV files. `figures.py` uses NumPy and Matplotlib to redraw the seed contrasts and reference-to-surface distance maps. Its optional argument is an output folder.

## Study populations

The new DTU panel uses every remaining object with an initially edgeless lower-quartile triplet after excluding calibration and development objects, scan 024 and objects with earlier follow-up reconstructions. Among initialized triplets with at least 12 points, take the first such triplet in the stored ranking per object. The 259-input graph survey was already available. This panel is conditional on graph failure and does not constitute a blind sample from DTU.

| Object | Rectified IDs | Prior rank | Original / expanded pairs | Continuation seeds |
| --- | --- | ---: | ---: | --- |
| DTU 097 | 39, 43, 47 | 7 | 0 / 3 | 1, 2, 3 |
| DTU 105 | 01, 34, 40 | 1 | 0 / 2 | 1, 2, 3 |
| DTU 114 | 05, 15, 29 | 1 | 0 / 2 | 1, 2, 3 |
| Rock A | 004, 024, 051 | 1 in the first angle group | 0 / 1 | 1 |
| Rock B | 003, 021, 064 | 1 in the second angle group | 0 / 0 | 1 |

Rock A and B are two inputs of the same object. The second dataset uses a separate, exploratory selection, after checking the full-size graphs. We fixed the first triplet of each angle group before fitting their surfaces. Images are resampled around the calibrated principal point to 1512 × 1008 for the centered camera model. New COLMAP tracks and view graphs are built on these images. Training uses half resolution. These graphs can differ from those screened on the original d4 images.

## Files and units

- Each of `dtu/` and `rock/` has a plan, camera graphs, one record per actual continuation in `runs/`, and a plain-text file with the 7,000 camera choices per triplet and seed in `traces/`. The same sequence digest must match every paired arm. The upstream seed argument is 22. Every continuation resets the random generators to the indicated seed after upstream initialization. A dedicated Python generator controls source-camera draws. Neighbor identities, the set of eligible pixels and GPU operations can still vary.
- The arm keys native, graph_native, complete and graph_corr denote DP-GS, Graph only, All pairs without correction and GDC-GS. For scan 097, appended neighbor lists are already complete. All pairs reuses the Graph only result including the measured time and draw trace. There are 36 policy entries and 33 distinct DTU continuations. Rock has eight distinct continuations. For Rock B the native and screened graphs coincide and no correction can run, but we retain the separate executions to expose run variability.
- The two score CSVs contain millimeters for distances, percentages for precision, recall and F1 and seconds for continuation time. Rates in per-run JSON files are fractions. The primary mesh uses the largest component rule, including ties and a minimum of 50 triangles. Raw keeps all components. The native launcher lacks a propagation counter. Missing counter values should not be imputed from the outcome. Empty graphs make the matcher inaccessible.
- The means tables average seeds within object. For DTU the final mean weights the three objects equally. The standard deviation columns use the sample SD within the fixed triplet. The DTU contrast table uses comparator minus method for distances and method minus comparator for rates. Seed means are paired across the three objects, and the exact two-sided sign-flip test uses one mean per object. The smallest attainable nonzero probability is 0.25. The cell counts describe the nine paired runs and have no independent-observation interpretation.
- Time in the main receipts includes training startup, the continuation, training-view evaluation, final saving and synchronization. Up to three workers shared each GPU in these batches. Use the separate profiles for a controlled comparison of the indicated iteration window.
- Rock uses the published gt_pcd.npy in millimeters, without alignment, with one point per 0.5 mm voxel. The custom metric applies the same input-view visibility and 20 mm clipping as the DTU comparison. No DTU volume, silhouette cleanup or spatial crop is applied to Rock predictions. The whole-object diagnostic drops the visibility filter. These scores are separate from the official Martine protocol.
- The numerical arrays in `coverage/` store per-pixel distances in micrometers from reference to surface, clipped at 20,000. A value of 65,535 denotes an unoccupied reference pixel. The projection uses the middle camera ID in sorted order and seed 1. Insets use the full triplet, prior to rasterization. This file can be regenerated with the full project, fitted meshes and `code/dtu/coverage.py`.

## Early training and timing

The profiling branches use scans 105 and 114, the two new objects for which screened and complete lists differ. They repeat the first 1,500 continuation steps under a 10,000-iteration schedule. They stop at step 4,500 and never supply a surface score. Each GPU processes one profile at a time. The order of Graph only, All pairs and GDC-GS is reversed between the two seeds and the two GPUs. For each branch, a digest verifies the same first 1,500 source draws as the corresponding full continuation.

In iterations 4,001 through 4,100 the program captures the center coordinates of sampled 7 × 7 patches whose three-channel mean confidence exceeds 0.6. The target location is the center of the actual plane-warped sampling grid. Reference depths enter a separate process after training. The check compares this center with the target projection of the front reference point at the same source pixel, subject to visibility agreement. Geometry and calibration errors can contribute to displacement. An outlier is not necessarily an incorrect feature identity.

In iterations 4,101 through 4,500 recording of matches is disabled. We measure synchronized wall time for the 400 steps including backpropagation, optimization and periodic updates. `profile/` includes the post-hoc direction counts and separate profiling receipts. `online.csv` gives each run's time in milliseconds per iteration and all nine geometric thresholds. `online_means.csv` reports the mean of run percentages and the pooled percentage separately. Numbers of anchor events are counts of repeated measurements.

## Optional regeneration on the original research environment

The analysis archive omits images, reference surfaces, upstream repositories, environment, model weights and optimizer states. The code folders contain the experimental interventions. Full reruns need the frozen parent project with the R16/R18 tools, R18 manifest and calibration, R19 screen and case inventory, and the original DTU and Martine files. Use a separate project copy. The scripts use the original relative paths.

1. Copy `code/dtu/` to `results/r20_review_20261228/` and `code/rock/` to `results/r20_rock_20261228/`. From the project root, set W to the absolute path of the first directory and K to that of the second. Copy the multiview scripts to W/multiview and reproduce those records as described in their README. The graph runs used CPU.
2. Run `bash "$W/env.sh" 0 "$W/prepare.py"`, then `bash "$W/env.sh" 0 "$W/warm.py" 0 1`, then `bash "$W/env.sh" 0 "$W/queue20.py"`. Jobs are lock-protected and may be distributed across workers.
3. Run `bash "$K/env.sh" "" "$K/prepare.py"` and then `bash "$K/start.sh" "$K"` on a two-GPU host. This separate branch uses the camera presets and original data from the credited Martine release described in the multiview notes.
4. After the full jobs, run `bash "$W/env.sh" 0 "$W/profile_queue.py" 0` and the corresponding GPU 1 command with both zeros changed to ones. Use `bash "$W/env.sh" "" "$W/coverage.py"` and `python3 -B "$W/export.py"` to create the small coverage and record archives. The exported records contain hashes of the original scores and training receipts, with machine-specific paths omitted. CUDA nondeterminism and elapsed times prevent byte-identical retraining guarantees.

