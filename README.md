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

`Porosity/First.nb` loads a 16-bit scan of a bone sample, 100 × 100 × 128 voxels, and shows it as a volume, as slices and in an interactive slice viewer. The raw file is not in the repository, but the full volume is stored inside the notebook. The voxel size and scan settings are not recorded.

## Check on a ball

A ball looks the same from every side, so all three eigenvalues should be equal. `3D-MIL/TestApprox.nb` runs the pipeline on a ball with a radius of 8 voxels:

| | Eigenvalues |
|---|---|
| Expected for an ideal ball | −0.156, −0.156, −0.156 |
| Notebook | −0.159, −0.112, −0.112 |
| Python re-run with the fix below | −0.151, −0.150, −0.144 |

**Known issue.** The notebooks check only the upper bound of the voxel index. In Mathematica, negative indices count from the end of an array, so a ray that leaves the volume on the low side comes back in from the opposite side and counts some voxels twice. This makes the ball look stretched. The fix is to also require every index to be at least 1. The notebooks still contain the original code.

This test checks the geometry of the code. It does not show whether the method can detect direction in a porous material.

## Notebooks

### `3D-MIL`: the main pipeline

| Notebook | Contents |
|---|---|
| `Part_1_Cubenization` | Crops a volume to a cube and makes it binary |
| `Part_2_PoresCounting` | Counts voxels along rays from the centre |
| `Part_3_DataDistribution` | Turns counts and angles into a 3D point cloud |
| `Complete_3D_Distribution` | Parts 1–3 together on a random volume |
| `Experiment`, `Compile_3D` | The same pipeline in one cell, with 15° and 3° steps |
| `Approx` | Least-squares fit of a quadric surface to random points |
| `Test1` | The pipeline on a ball, with a 7.5° step |
| `TestApprox` | The full chain on a ball: rays, surface fit, tensor, eigenvalues |
| `2D-pixels`, `3D`, `22`, `Kak_eto_bylo` | Early drafts |

`3D-MIL/R/Interpol` holds point coordinates exported to CSV and the start of an R notebook.

### `Porosity`: the bone scan

`First.nb` views the scan and measures the areas of connected regions in one slice.

### `Interpolation`: a separate exercise

Curves read from gear design charts and fitted with quadratic polynomials. It is not related to bone.

## Open the files

The `.nb` files were made with Mathematica 11. They open in Mathematica or in the free [Wolfram Player](https://www.wolfram.com/player/). `First.nb` is 56 MB, so it takes a while to load, and it imports the scan from a local path that has to be changed before a re-run.

The Python scripts read the scan stored in `First.nb`, so they work without Mathematica:

```bash
pip install numpy scipy matplotlib
python scripts/make_figures.py          # pictures of the scan and the ray method
python scripts/bone_tensor.py bone      # fabric tensor
python scripts/bone_tensor.py figure    # figure with the result
```

`bone_tensor.py` also has the tasks `synthetic`, `stability`, `noise`, `centres` and `short_axis`, which reproduce the checks above.

## Next steps

- [ ] Find the voxel size and scan settings of the sample
- [ ] Count boundary crossings instead of voxels in the notebooks
- [ ] Fix the lower bound check in the notebooks
