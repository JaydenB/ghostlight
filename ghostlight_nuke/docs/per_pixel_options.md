# Image / alpha to flare at 2K and 4K: options to test overnight

Every option below is scored the same way, against the exact answer. `dev/overnight.py` renders the **reference** once per shot:
every source pixel is its own light, with full rays, full resolution and no grouping. It then renders each candidate and writes
the light kept, the relative error, PSNR, correlation and the time to `results.csv`, with a picture per candidate. The reference
is the node's new "every pixel (reference)" switch, so it can also be rendered in Nuke.

## What a frame costs now

| | measured | 2K plate, about 20k bright pixels | 4K plate, about 80k |
|---|---|---|---|
| Reference, per light, all ghosts, 16 wavelengths | 86 ms (M1 Pro, test run alongside) | about 30 min | about 2 h |
| Grouped into 1024 lights | 11.5 s at 960x540 | about 45 s | about 3 min |

These are M1 Pro numbers. A recent NVIDIA card should be several times faster, but that is not measured: no CUDA here.

The dry run at 960x540 (street scene, 1,263 lights) already says something. Past about 1,000 groups the error stops falling:
1.2% relative error at both 1,024 and 4,096. What is left comes from the half-resolution ghost render and the reduced rays that
grouped mode uses, not from grouping. So the first overnight runs should vary **those**.

## The options

### 1. Exact, every pixel (built: "every pixel (reference)")
Each bright pixel is a light. It is the slowest option and the ground truth. 2 h a frame at 4K is within your budget on a good GPU.
**Test:** its own convergence. Run rays 160 against 320 and 16 against 32 wavelengths on a crop, so we know the reference is
right.

### 2. Ghost-by-ghost image operator: anchors, warps and FFT (BUILT: "ghosts by anchor grid"; see the README for measurements)
A ghost of a light at y is nearly the same shape wherever y is, moved by a smooth map c_g(y). That map is close to a point
reflection about the frame centre, and its shape changes slowly across the frame. So for each ghost:
- Split the frame into overlapping tiles with smooth weights.
- In each tile, warp the source by the ghost's local position map. That map is affine, from the centroid Jacobian the renderer
  already computes.
- FFT-convolve the warped tile with that ghost's image at the tile centre, rendered exactly with the light as a point.

Positions are right to first order everywhere. Shapes are exact at the tile centres and blended between them. Shrinking the
tiles converges to the reference.

Cost: ghosts x tiles x one FFT convolution. 48 ghosts x 64 tiles x about 30 ms comes to about 1.5 min a frame at 2K, whatever
the plate. Big soft ghosts can go at quarter resolution, which cuts that by 4-10x.

**Test:** 16, 64 and 256 tiles against the reference, wide open where shapes change most, and stopped down.

### 3. Eigen-shapes: PCA or a small neural field (ML, but not in the renderer)
Each ghost's shape changes smoothly over the field, through cat's eye clipping and the iris turning. Do this per lens and f-stop:
- Render each ghost at a few hundred field positions, aligned on its centre.
- Take the principal components. Usually 4-10 explain more than 99% of the light.

The ghost layer becomes sum_k conv(warp(src x a_k(y)), B_k). The weights a_k(y) are smooth, so a tiny MLP or a bicubic table
holds them. That is fewer FFTs than tiles and no seams. The ML only compresses exact renders, and its error is measured.

**Test:** number of components against error. The basis can also be trained overnight over f-stop, so it covers iris pulls.

### 4. Polynomial optics: faster rays for the reference (Hullin 2012, the source is in your papers folder)
Fit sparse polynomials per ghost: pupil, field and wavelength go in; sensor position, stop position and transmittance come out.
Evaluate those instead of intersecting 20-50 surfaces.
- Speed: about 5-10x on long lenses such as the Vivitar zoom; less on short ones.
- Effect: per-pixel exact becomes 10-20 min a frame at 4K.
- Fitting: overnight, per lens and zoom.

**Test:** the fit error in pixels and the ghost-layer error against ray tracing.

### 5. Learned culling and ray budgets: the ML that finds paths sooner
Per light, most of the 48 ghosts are dark or clipped away, and the renderer spends a probe and a mesh on each.

Train a small network per lens, with the probe results as free training data. It maps light position and ghost to:
- whether the ghost survives,
- its share of the light,
- how sharp it is.

Then each light only gets the ghosts that matter, with dense meshes on sharp ghosts and coarse ones on soft ghosts.

A wrong guess costs time, not truth: a pixel-wise check against the reference catches any lost light. Expected gain is 3-10x
on plates with many dim sources.

**Test:** the light kept, which should be about 0.999, against the speed-up.

### 6. Ghost budget by brightness (no ML, a day's work)
Bright lights get all 48 ghosts; dim ones only the ghosts carrying, say, 99% of their light. The ghost ranking per lens is
already stored, and pixel brightness varies over orders of magnitude, so this is a large saving on real plates.

**Test:** budget thresholds against error.

### 7. Changed pixels only, for moving shots
Keep each light's ghosts between frames, keyed by position and brightness. Re-render only lights that moved more than a fraction
of a pixel or changed in brightness. This is Scandolo et al.'s progressive update.
- Static camera with blinking practicals: near-zero cost after the first frame.
- Locked-off night street: a big win.

### 8. Sources with distance: a Z input
Lights near the lens are not at infinity. Their direction changes across the pupil and they are out of focus, so their ghosts
differ. A depth channel would give each source its distance. GhostLight's engine only does infinity (see the anamorphic audit),
so this would be new physics, tested against a brute-force trace at finite distance.

### 9. Source spectra
Coatings colour each ghost by wavelength, so a sodium lamp's ghosts are not a white light's ghosts tinted orange. A spectrum per
masked source (sodium, mercury, LED, tungsten, daylight), or an RGB-to-spectrum uplift (Jakob and Hanika 2019), puts the right
colour into every ghost.

**Test:** colour error against a reference rendered from the true spectrum.

### 10. Denoise or upsample a cheap render (ML, last resort)
Render at quarter resolution with few rays and upsample with a network trained on reference pairs. It is the fastest option, but
it is the only one whose errors aren't bounded by physics, so it is only worth it if 2-6 are not fast enough.

## Suggested first night
1. The reference on two real plates, at 2K and 4K, wide open and stopped down, plus its own convergence check (option 1).
2. The built-in candidates in `dev/overnight.py`: group counts, previews, rays and wavelengths. This separates grouping error
   from resolution and ray error.
3. Then pick between 2 and 3 (they share code) and 5 or 6 for speed. I can build any of them against these references.
