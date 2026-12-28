# Camera graph experiments on larger DTU view sets and on Martine Rock

## Recompute the reported numbers

Run `python -B summarize.py` here with Python 3.10 or later. The summary uses only the standard library and the supplied JSON files in `records/`, `visibility.csv` and `rock_audit.csv`. It checks all 24 input sets, the camera order, threshold decisions, capped pose lists, directed expansion, and sparse audit counts. It writes four derived tables.

| File | Contents |
| --- | --- |
| cases.csv | One row per input set, including image IDs, points, directed edge counts, sources without outgoing neighbors, weak connectivity, time and reference overlap |
| directions.csv | One row per possible direction, with the pose, added or excluded decision, angle, separation, eligible support and spatial coverage |
| summary.csv | Counts summed within each panel and overlap averaged equally over its scenes |
| rock_empty_audit.csv | The two groups of undirected pairs in the six targeted Rock triplets, with mask and distance checks |

The graph step starts after fixed-pose sparse triangulation. It reads the sparse model and images, computes pair statistics, and constructs the pose and expanded lists. Its single measured wall time per input set includes these operations only. It does not measure Gaussian training, dense matching or mesh extraction. Every graph is built from the specified images only. The visibility reference, object masks and reference point cloud enter separate checks after graph selection.

## DTU

For each of the eight development objects, take the nine lowest distinct rectified light-3 IDs present in the archived image subset. For five views, take entries 1, 3, 5, 7 and 9 in the same list. The exact lists in `screen_views.py` fix the selection even if more images are later acquired. Independently repeat feature detection, exhaustive matching and fixed-camera triangulation for each set. Use the original centered 1520 by 1120 input crop and metric extrinsics. The pose criterion requires an axis angle below 45 degrees and center separation strictly between 0.01 and 3 metres. For each source, retain at most four candidates by distance and then angle, as in the upstream DTU setting. This cap can produce asymmetric lists. Expansion retains each list and appends every missing direction accepted by the original track rule. The expanded lists have no four-neighbor cap.

| Views per object | Pose / expanded / complete directions | Isolated sources before / after | Weakly connected sets before / after | Mean reference Jaccard, complete / expanded |
| --- | --- | --- | --- | --- |
| 5 | 78 / 122 / 160 | 4 / 1 | 5 / 6 | 0.7274 / 0.7494 |
| 9 | 243 / 475 / 576 | 0 / 0 | 8 / 8 | 0.7253 / 0.7440 |

The screen omits 23.75% and 17.53% of the complete directed lists, respectively. It examines every candidate pair. Edge counts alone cannot establish a runtime advantage. At nine views all eight pose graphs were already weakly connected.

`visibility.py` implements the same DTU reference-only sampling as the original triplet selection. After observation and plane filtering it retains one point per 2 mm voxel. Reference visibility uses the official 1600 by 1200 images, half-size raster and 2 mm depth tolerance. Jaccard is the intersection divided by the union of the visible reference-point sets for two cameras. The 288 unordered pair values in `visibility.csv` include a check against the 24 original triplets. The largest absolute discrepancy in triplet mean overlap was below 2e-16. The analysis assigns this value to each direction, averages over directions within a set, and then averages over objects. Blank fields mean there were no directions of that kind. The comparison of added and excluded directions restricts both means to the same objects with both categories, five objects at five views and seven at nine views. Visibility is a measure of common support. It does not evaluate correspondence correctness.

## Martine Rock

Data and converter credit goes to R. Bruneau, B. Brument, F. Giraud, B. Sigrist, S. Jecklin, P. Fürnstahl, B. Menze and L. Calvet, [Martine dataset](https://doi.org/10.7910/DVN/2BEPEH), CC BY 4.0. The scripts use the [publisher's converters](https://github.com/martine-benchmark/martine-dataset) on the MVS d4 release. The image processing uses their paper tone map, 2392 by 1594 pixels, a +0.5 pixel principal-point shift for COLMAP, the reference frame and metric translation in metres. The original 4 by 4 grid spans the full image. Graph construction uses the DTU thresholds unchanged. The converter's reference frame is a fixed axis convention and requires no object geometry.

The official front3 preset retained its four directed links. The official 360_6 preset gained six directions from an empty pose graph, leaving one isolated source. The separate stress panel excludes all preset images. Enumerate remaining triplets, restrict the smallest axis angle to at least 45 degrees and greedily take three disjoint triplets closest to sorted angles (50, 50, 90) degrees, then another three closest to (65, 65, 110) degrees. The score is the sum of squared angular differences. Break ties by ascending image IDs. All six sets are disjoint by image but share one object. The original graph is empty in all six by design. Four gain at least one link, one becomes connected and nine of 18 views acquire a neighbor.

`audit_rock.py` independently checks COLMAP binary intrinsics, rotations, translations, image hashes and interior track counts. `rock_audit.csv` reports the number of shared interior tracks observed inside the object masks at both ends and within 0.5, 1 and 2 mm of the published 9,807,572-point reference cloud. The checks cover all interior tracks before track quality filtering. Each recorded observation is one track in one unordered camera pair. A track observed in three views may contribute in three pairs. The proximity test uses the fixed coordinate frame, converts metres to millimetres, and searches 2 mm spatial bins and their 26 immediate neighbors. It is exact for these three thresholds. A point close to the surface can still have an incorrect correspondence.

In the six targeted triplets 1,778 of 1,780 pair-track observations fell inside both masks. Of the 978 observations on added pairs, 978 lay within 1 mm of the reference. On excluded pairs, 799 of 802 also met this check. Ten of 13 excluded pairs had at least 12 qualified tracks but failed the three-cell coverage threshold. Spatially concentrated tracks can remain geometrically accurate. These counts concern sparse initialization and cannot establish lower dense mismatch rates or higher reconstruction accuracy.

## Optional raw regeneration

The following steps require the Linux R18 project, its Python environment with pycolmap 3.12.6, NumPy, Pillow, SciPy, OpenCV with EXR support and plyfile, the original DTU and Martine data, and their project directories. Run the scripts from the project root. Place the scripts in an empty new folder W, keeping the archived records separate. Add the project's tools/r16-python, scripts and scripts/r18 to PYTHONPATH as in the R18 environment. OpenCV, OpenMP and BLAS thread limits follow the original CPU pipeline. This command sequence does not train any networks.

```sh
python -B "$W/screen_views.py"
python -B "$W/screen_rock.py"
python -B "$W/visibility.py"
python -B "$W/audit_rock.py"
python -B "$W/summarize.py"
```

The screen scripts create intermediate images and sparse models under W/work. They skip successful records on rerun. When reproducing DTU visibility, use the archived image subset as described above. Newly detected features and run times may vary by environment. The provided records permit offline analysis without either dataset.
