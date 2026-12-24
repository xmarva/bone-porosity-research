# Bone Porosity Research

Experiments in Wolfram Mathematica on the 3D structure of porous bone: how much bone lies in each direction, and how to describe that with a tensor.

![Bone sample in 3D, slices along three axes and a slice split into bone and pores](imgs/bone_scan.png)

These are early research notes, not a finished package. The notebooks try out a ray-counting method on synthetic volumes. A Python script applies it to the bone scan and compares it with the classic mean intercept length (MIL). Only MIL turned out to measure direction, so the result below uses MIL.

## Result

The sample has a weak preferred direction. Its fabric tensor, scaled to a trace of 1:

| | Axis 1 | Axis 2 | Axis 3 |
|---|---|---|---|
| **Axis 1** | 0.319 | 0.001 | −0.008 |
| **Axis 2** | 0.001 | 0.340 | −0.006 |
| **Axis 3** | −0.008 | −0.006 | 0.341 |

| Principal direction | MIL, voxels | Vector |
|---|---|---|
| Long | 9.5 | (−0.23, −0.60, 0.77) |
| Middle | 9.1 | (−0.20, 0.80, 0.56) |
| Short | 8.6 | (0.95, 0.02, 0.30) |

![Test of both methods on known volumes, MIL ellipsoid of the bone and comparison with the noise level](imgs/bone_tensor.png)

- **Strength.** The long axis is 1.10 times the short one. In 16 random volumes without a preferred direction the ratio never exceeds 1.06, so the effect is small but above the noise.
- **Direction.** Bone segments are slightly shorter roughly along axis 1. The long axis is not reliable: in eight parts of the sample it turns by 14–63° from the overall direction.
- **Threshold.** Moving the threshold between bone and pores by up to 200 grey levels keeps the ratio between 1.10 and 1.19.
- **Main caveat.** The voxel size is unknown and is assumed to be the same along all axes. If the scan step along axis 1 differs by about 8%, the measured direction may be an artifact.

The axes are the array axes of the stored volume. The tensor is measured in a ball inside the central cube of 100 × 100 × 100 voxels.

## Structure of the sample

How porous the sample looks depends on where bone is separated from pores. The scan has one broad brightness peak instead of two, so it does not say where bone ends. The table shows the automatic threshold (Otsu's method) and a shift of 200 grey levels to each side.

| | Lower, −441 | Automatic, −241 | Higher, −41 |
|---|---|---|---|
| Porosity | 31% | **52%** | 72% |
| Mean strut thickness, voxels | 8.1 | **6.4** | 5.2 |
| Mean pore size, voxels | 6.4 | **8.0** | 10.1 |
| Pore volume in one connected part | 94.1% | **99.8%** | 99.9% |
| Conduction, best axis / worst axis | 1.07 | **1.11** | 1.20 |
| The same in random volumes, maximum of 16 | 1.02 | **1.05** | 1.20 |

![Brightness histogram with three thresholds, mean sizes and conduction ratio at different thresholds](imgs/bone_structure.png)

- **Porosity.** It cannot be stated as one number without a scan calibration: a different threshold moves it between 31% and 72%.
- **Connectivity.** The pores form one open network, and so does the bone: at least 99% of it is connected at every threshold.
- **Direction.** If bone conducted heat and pores did not, the sample would conduct best along axis 3 at every threshold. This agrees with the fabric tensor, whose long axis is closest to axis 3 and short axis to axis 1. At the highest threshold the difference is about the same as in the most uneven random volume, so there it proves nothing.
- **Parts of the sample.** Axis 3 is the best one in six of eight parts, and axis 2 in the other two. The direction is weak and not the same everywhere.
- **Accuracy.** On plates and rods 4 to 10 voxels thick, the measured thickness is within 0.5 voxels of the true one; balls come out about 1 voxel too small. On a grid twice as fine, conduction in the middle of the sample is 6–7% higher, but the ratio between axes stays the same.

Thickness is the diameter of the largest ball that fits inside a strut or a pore at each point. As with the tensor, the voxel is assumed to be a cube.

## The notebook method

Porous bone is not the same in every direction: its struts tend to line up with the load. A single porosity number cannot show that, but a tensor can.

1. **Prepare the volume.** Crop it to a cube and split it into bone (1) and pores (0).
2. **Cast rays.** From the centre, send rays in all directions at a fixed angular step and count the bone voxels on each ray.
3. **Build a point cloud.** For each ray, place a point in its direction at a distance equal to the count.
4. **Fit a surface.** Fit a quadric surface, ideally an ellipsoid, to the points by least squares.
5. **Read the tensor.** The quadratic part of the fit is a symmetric 3 × 3 matrix. Its eigenvectors give the main directions of the structure, and its eigenvalues show how strongly they differ.

![Rays over a bone slice with counted voxels, and the resulting points](imgs/ray_method.png)

*Steps 2 and 3 on one slice of the scan, with a 15° step. This is an illustration, not a result.*

### Why it does not measure direction

On a long ray, the share of bone is on average the same in every direction, however stretched the structure is. Counting voxels shows how much bone there is, not how it is oriented. MIL counts how often test lines cross the boundary between bone and pores, and that does depend on direction.

Random volumes stretched by a known factor show the difference:

| True long/short ratio | Voxel count, mean of 3,000 centres | MIL |
|---|---|---|
| 1.00 | 1.06 | 1.02 |
| 1.50 | 1.07 | 1.50 |
| 2.00 | 1.08 | 1.96 |

With a single centre, as in the notebooks, the answer depends on where the rays start. For the bone scan the ratio is 1.36 from the middle of the cube, and between 1.21 and 1.52 for most other start points.

## Data

[`notebooks/bone_scan.nb`](notebooks/bone_scan.nb) loads a 16-bit scan of a bone sample, 100 × 100 × 128 voxels, and shows it as a volume, as slices and in an interactive slice viewer. The raw file is not in the repository, but the full volume is stored inside the notebook. The voxel size and scan settings are not recorded.

## Check on a ball

A ball looks the same from every side, so all three eigenvalues should be equal. [`6_ball_test.nb`](notebooks/6_ball_test.nb) runs the pipeline on a ball with a radius of 8 voxels:

| | Eigenvalues |
|---|---|
| Expected for an ideal ball | −0.156, −0.156, −0.156 |
| Original code | −0.159, −0.112, −0.112 |
| Corrected code | −0.149, −0.148, −0.141 |

**What was wrong.** The original code checked only the upper bound of the voxel index. In Mathematica, negative indices count from the end of an array, so a ray that left the volume on the low side came back in from the opposite side and counted some voxels twice. This made the ball look stretched. The notebooks now check both bounds. The corrected values were computed in Python; the same calculation reproduces the saved result of the original code.

This test checks the geometry of the code. It does not show whether the method can detect direction in a porous material.

## Notebooks

Start with the numbered notebooks. Each one explains what it does and what the variables mean.

Three errors in the original code are corrected, and each notebook lists its own corrections:

- **Index bounds** (notebooks 2, 4 and 6): the code checked only the upper bound.
- **Rounding** (notebooks 2 and 4): `Round` could not decide exact values equal to 1/2, so some lookups failed.
- **z coordinate** (notebooks 3 and 4): it used the wrong angle.

Results saved with the faulty code were removed. Evaluate a notebook to see its output.

| Notebook | Contents |
|---|---|
| [`1_prepare_volume`](notebooks/1_prepare_volume.nb) | Crops a volume to a cube and makes it binary |
| [`2_count_voxels_on_rays`](notebooks/2_count_voxels_on_rays.nb) | Counts voxels along rays from the centre |
| [`3_build_point_cloud`](notebooks/3_build_point_cloud.nb) | Turns counts and angles into a 3D point cloud |
| [`4_pipeline_on_random_volume`](notebooks/4_pipeline_on_random_volume.nb) | Steps 1 to 3 together on a random volume |
| [`5_fit_quadric`](notebooks/5_fit_quadric.nb) | Least-squares fit of a quadric surface to random points |
| [`6_ball_test`](notebooks/6_ball_test.nb) | The full chain on a ball: rays, surface fit, tensor, eigenvalues |
| [`bone_scan`](notebooks/bone_scan.nb) | Shows the bone scan and measures the areas of connected regions in one slice |

### Drafts

[`notebooks/drafts`](notebooks/drafts) holds earlier versions with the original code, including the errors listed above. Some cells are unfinished and do not run.

| File | Contents |
|---|---|
| `pipeline_15_degrees`, `pipeline_3_degrees` | The pipeline in one cell, with two angular steps |
| `ball_7.5_degrees` | The ball test with a 7.5° step |
| `ray_counting_steps`, `ray_counting_steps_short` | How the ray counting was built |
| `voxel_indexing` | First tests of addressing voxels in a 3D list |
| `point_cloud_experiments` | First attempts at the 3D points |
| `r_export` | Point coordinates exported to CSV and the start of an R notebook |
| `test_image.pdf` | A test image: a black grid with one white cell |

### A separate exercise

[`Interpolation`](Interpolation) is not related to bone. [`gear_chart_curves`](Interpolation/gear_chart_curves.nb) holds curves read from gear design charts and fitted with quadratic polynomials. The scanned charts are next to it.

## Open the files

The `.nb` files were made with Mathematica 11. They open in Mathematica or in the free [Wolfram Player](https://www.wolfram.com/player/). GitHub shows only their source text. `bone_scan.nb` is 56 MB, so it takes a while to load. What to change before a re-run is written at its top.

The Python scripts read the scan stored in `bone_scan.nb`, so they work without Mathematica:

```bash
pip install numpy scipy matplotlib
python scripts/make_figures.py          # pictures of the scan and the ray method
python scripts/bone_tensor.py bone      # fabric tensor
python scripts/bone_tensor.py figure    # figure with the result
python scripts/bone_structure.py bone   # porosity, sizes and conduction
python scripts/bone_structure.py figure # figure with the structure, takes a few minutes
```

`bone_tensor.py` also has the tasks `synthetic`, `stability`, `noise`, `centres` and `short_axis`, which reproduce the checks of the tensor. The checks of the structure are the tasks `check`, `parts` and `noise` of `bone_structure.py`.

## Next steps

- [ ] Find the voxel size and scan settings of the sample
- [ ] Choose the threshold between bone and pores from a scan calibration
- [ ] Count boundary crossings instead of voxels in the notebooks
- [ ] Re-run the corrected notebooks in Mathematica and save the new results
