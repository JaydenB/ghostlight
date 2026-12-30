# GhostLight for Nuke: C++ plugin

This plugin traces lens ghosts from real lens prescriptions and adds the light's own scatter on top of the plate: the
aperture's starburst, rainbow streaks off marks on the front glass, the sensor's grid flare and veil. The light is either one tracked light, or **every bright pixel of a
source, masked by alpha**. It renders on the GPU: **CUDA on Linux and Windows** (the default) and Metal on an Apple Silicon
Mac. Without a GPU the same code runs on CPU threads: the same frame, aperture marks included, only slower. The GhostLight
tab says which one is rendering. Optional flares, traced from the same light and lens: the **edge flare** (the light the
lens lets into the camera body, off the body's walls: BodyFlare's renderer, inside GhostLight); three of the lens's own
barrel: the **barrel loops** and the **Soviet ring**, each a rainbow and a soft white, and the **Lip Ring**, a rainbow ring
centred on the lens; and the **matte box / barn door flare** (bands along the frame's edges off a matte box's walls,
or out-of-focus bars at the edges off barn doors or flags swung in). Every flare type is on one list on the GhostLight tab with its own on / off, **solo** and gain; each has its
details on its own tab.

![panel](ref/panel.png)

The picture is drawn from the node's knob definitions (`dev/panel_sheet.py`), not a screenshot.

**[Every knob as a GIF](knobs/README.md)**, tab by tab.

In the GhostLight repository this folder is `ghostlight_nuke/`. It builds on its own and does not use the engine in
`ghostlight/` yet; moving its features into the engine and the Designer is planned in [PORT.md](PORT.md).

## Install

### Linux (CUDA)

Needs Nuke's NDK, CMake 3.18+, the CUDA toolkit (11.8+: nvcc and cuFFT) and a GCC that toolkit supports. Nuke 16 uses GCC 11.

```bash
./build_linux.sh /usr/local/Nuke16.0v8
NUKE_USER_DIR=~/.nuke ./install.sh
```

`build_linux.sh` builds `build-linux/GhostLight.so` for every NVIDIA generation from Volta (sm_70) to Hopper (sm_90). To build
for your cards only, use `-DCMAKE_CUDA_ARCHITECTURES=89`. With `-DGHOSTLIGHT_CUDA_STATIC=ON`, render nodes don't need CUDA
libraries, only the NVIDIA driver. Every machine that renders the script needs the plugin, built for its Nuke major.minor.

### Mac (Metal)

```bash
./install.sh            # builds build/GhostLight.dylib first if needed
```

`install.sh` puts the plugin, the `ghostlight_cpp` Python helper (behind the Load button) and a **Filter > GhostLight** menu
entry in `~/.nuke`. `./install.sh --uninstall` removes them. Restart Nuke.

## Use

Inputs: **plate** (optional) and **source** (optional, for per-pixel mode: what flares; the plate if nothing is connected).

**GhostLight tab**
- **lens**: 32 built-in lenses -- the Helios 44-2, the Mir-1B 37 and the Super-Takumar 50 (fitted versions of their
  patents), the Canon 50 f/0.95 Dream, GhostLight's own, six imagined Helios lenses and ten projector anamorphics (below) -- or your own `.lens` file.
- **coatings, seed**: the coatings on the lens's air-glass surfaces (below).
- **source**: **xy position** (one light, at light position, with light size), or per pixel. Per pixel uses mask channel and threshold, then:
  - **ghosts by anchor grid** (the default): each ghost is rendered exactly at a grid of anchors and spread over the image with
    FFTs (below), set by **anchors across**;
  - **ghosts by grouped lights**: the bright pixels grouped into at most **max sources** lights;
  - **every pixel (reference)**: each source pixel its own light, at full quality. That is slow and exact.
- **motion blur** (xy position; greyed out per pixel): the flare follows the light across the shutter, half a frame centred
  on the frame (a track sits in the middle of the streak it was measured on). The light position is read at every sample, so
  link it to a track or animate it, along a curve or towards the centre as you like. The renders are spaced so the ghosts
  move about 3 px between them (up to 32) and are smeared along the path between renders. The starburst, grid flare and veil
  are placed at the light every half pixel along its path, so their streak follows a curve and the starburst's core isn't
  blurred twice. A light that hardly moves gets one render, so the checkbox costs nothing on a still light.
- **exposure, colour**. One light: exposure 0 is a light whose direct image would sum to 1e5 on the lens axis. Off axis the
  lens vignettes it and the ghosts follow the lens's own transmission, so a light panned in from far off frame fades in
  smoothly (before 2026-12-04 the ghosts were divided by the light's own vignetted direct beam and flashed at the frame edge).
- **Flare types**: every element on one list, each with on / off, solo and gain (below). The matte box / barn door
  flare has a **preset** menu.
- **film back, IR-cut filter, f-stop, focus distance, blades, rotation**. (The IR-cut filter serves the edge flare, the
  barrel's flares and the matte box flare.) Focus distance is in metres, 0 = infinity; picking an anamorphic
  sets 3 m (other lenses infinity; a focus you set is kept). The light is at infinity, so focusing closer defocuses it. An
  anamorphic focuses each way on its own, from its two focal lengths (Newton's x' = f^2 / (s - f) per meridian): its
  out-of-focus light takes the design's own shape -- desqueezed, an upright oval for a front anamorphic. (Before 2026-12-08
  one shift served both ways, which drew an anamorphic's out-of-focus light and small ghosts 3.6-5x too wide.)
- **hood, depth, clearance** (In front of the lens): a round hood or a matte box keeps light from outside the frame off the
  front element (below). The same knobs, names and ranges as BodyFlare's: link them and both nodes see one hood.
- **ghost paths** (Quality tab; called paths, beside the ghosts' gain, before 2026-12-17): how many of the lens's ghost paths to trace, from the top of its list (the info line
  says how many it has and how much of their light that is). 48 by default; up to every path the lens has -- a ghost path
  is a pair of surfaces the light bounces between, so a lens of many surfaces has hundreds (the 25 mm projector anamorphic 285
  that reach the sensor). More paths fill in the fainter ghosts and the small bright ones; time grows with the count. The
  lists put the most light first; for the projector anamorphics, and past the first 96 of any lens, every fourth pick is
  instead the brightest small ghost left (a focused spot or hairline holds little light but is what the eye goes to). The
  **Pairs** tab switches the first 96 on and off.
- **output** (plate + flare, flare only, sources) and separate layers.

**Every element: on / off and solo.** Fifteen elements, twelve on the GhostLight tab (**Flare types**) and three on the Scratches tab, each with
its own checkbox, a **solo** and a **gain** beside it: ghosts; veil and starburst (details: Source scatter
tab); aperture reflection (Aperture); pixel diffraction (Source scatter); edge flare (Edge flare); the barrel loops and their soft white, the Lip Ring, the Soviet ring and its soft white
(Barrel); the matte box / barn door flare (Matte box); and front glass marks, rear glass marks and front glass scratches (Scratches). How many rays each traces is on the Quality tab. (Until 2026-12-17 each checkbox sat in its type's own section; the knob names are unchanged, so
older scripts keep their settings.)
- **Solo** shows only that element, and any other soloed one: while any solo is on, the rest are hidden, checked or not. A
  soloed element shows even with its checkbox off. The top of the GhostLight tab says which solos are on.
- Soloing an element that is on **renders nothing**: the node keeps every element apart and only changes what it adds up.
  Clearing the solos gives back the full frame exactly. Soloing an element that is off renders it, once.
- **Off greys its section**: an element's own knobs are greyed while its checkbox and its solo are both off. Its checkbox
  and solo stay live. Knobs that two elements share (the bevel's grind, the loops' metal, the barrel's rays) stay live while
  either is on.
- The layers output follows the solos: a hidden element's layer is black.

![each element soloed](ref/solo_contact_sheet.png)

**Coatings** (GhostLight tab): real thin-film stacks on every air-glass surface, so ghosts take their colour from them through
every reflection and transmission.
- **as in the lens data**: what the lens file says. The built-in patent lenses are uncoated: bright grey ghosts with
  rainbow edges.
- **uncoated**: bare glass, whatever the file says.
- **Canon FD**: Canon's coatings. Gold and yellow
  ghosts, a little violet, no green; the ghosts are a few percent as bright as uncoated (3% on the 50 f/0.95).
- **Helios**: two makes of the Helios 44. Seed 0 (and seeds 6, 8, 10): lavender and
  purple ghosts, pink-magenta, orange-red rims on the rings; single MgF2 coats at 505 and 540 nm, and at seed 0 one bare
  surface (the big pale disc wide open). Seeds 1, 5, 7, 9: the blue make, periwinkle rims; single coats at
  620 nm. Seeds 2, 3, 4: a mix of the two makes' coats on one lens.
  Seeds 1-10 have no bare surface, so none of their ghosts goes neutral.
- **Vivitar**: amber-brown ghosts with small violet and pink ones. An orange multicoat, a yellow
  one (an orange x yellow ghost is amber) and a violet single coat.
- **Warm Vintage, Cool Vintage**: generics from single MgF2 coats, early two- and three-layer coats and some bare surfaces
  (brighter ghosts). Warm: amber, honey, rose gold, copper, tobacco, straw, tungsten, brass, cherry, peach, blush.
  Cool: steel blue, periwinkle, violet, azure, ice, indigo, cobalt, lavender blue, twilight, sky, deep blue.
- **Warm Modern, Cool Modern**: generics from broadband multicoats, nothing bare (dim, saturated ghosts). Warm: gold, amber,
  copper red, rose, saffron, blood orange, champagne, bronze, sunrise, tangerine, ruby. Cool: blue night (seed 0:
  blue ghosts, a pale disc with a pink-violet rim, blue-white dots, a little mint), teal,
  violet, cobalt, cyan, emerald teal, arctic, ultramarine, azure, amethyst, sapphire.
- **seed** (0-10): another lens of the same make. Seed 0 spreads the preset's coats evenly over the surfaces; every other
  seed deals the same coats to other surfaces and gives each its own thickness error (2%, a coating chamber's tolerance),
  so seeds differ in which ghost is which colour, not in the make's look. The four generics are different: each seed is a
  different make (the names above, in seed order), so the seed changes the colour itself, and the brightness (a bare-heavy
  vintage make's ghosts are ten times a premium multicoat's).

The generics were composed from each coat's colour as GhostLight renders it (`dev/coatings/render_survey.txt`: every
candidate coat alone on three lenses), not from the reflectance arithmetic: a multicoat's residual reflection is a fraction
of a percent with fine structure, and on real lenses (glass from n 1.5 to 1.9, steep angles on curved surfaces) it renders far
from what the pair arithmetic predicts (the 1980s "blue" multicoat renders yellow). Every make was then checked as rendered.

A preset is a family of real stacks, not one lens's prescription (makers didn't publish theirs). Canon FD: three
four-layer multicoats (MgF2 / ZrO2 / Al2O3) whose residual reflection rises out of the blue and stays up, so their ghosts
are gold, yellow and orange, and a single MgF2 coat reflecting blue and red (violet). No pair of them makes green: a yellow
coat that turns greenish at an angle, or a coat that reflects blue and green, would, as a yellow x blue ghost keeps only the
green between them. Helios: two single MgF2 coats and a few bare surfaces. Each stack is baked on the lens's own
glass into a table of reflectance by wavelength and angle (the transfer-matrix method, as the engine's `tmm.h`), which the
tracer reads at every surface.

![Ghosts](ref/card_ghosts.png)

![Helios 44-2 with the Helios coatings at f/2, f/2.8, f/4](ref/helios_coating.png)

**Aperture tab**: the iris and what's on the glass. They shape the ghosts. The starburst shares the blades (count,
rotation, curvature, wear) but has its own marks (Source scatter tab).
- **set to**: fills the sliders from a preset.
- **blade curvature, uneven blades**: the iris shape, kept to the f-number's area.
- **dust, scratches, smear, hairs, onion rings**: marks on the glass, each with its own **seed (0-10)**. Uneven blades have a
  seed too. Onion rings run 0-20: 1 = 9 nm deep (a good asphere, barely visible), from about 5 a fine ripple shows through
  the ghosts, 20 = 180 nm (a rough moulded asphere).
- **ringing** (0-40): Fresnel diffraction at the ghosts' iris edges and around the marks. 1 = physical: each ghost's
  propagation distance comes from the lens's ray matrices, it isn't chosen. Above 1 exaggerates the fringes (the plain iris
  plus that many times the fringes, never below 0): from about 10 they show as fine rings and a rainbow edge on the soft,
  defocused ghosts. 0 - 1 render as before.

**Source scatter tab**: the details of three layers: the veil, the starburst and the grid flare (their on / off, solo and gain: the GhostLight tab).

- **Veil**: the engine's glare spread function: **spread** (the size of its bright core) and **falloff** (how fast it fades outside it).
- **Starburst**: the light's diffraction star and glow: one point spread function for the whole frame
  (`src/gl_starburst.h`). **It is its own lens, the same whatever lens prescription is chosen**: switching from the Helios
  to the Canon keeps a tuned starburst exactly (checked to the bit across five prescriptions). The lens's vignetting doesn't
  dim it either. It shares the frame's f-stop and blades (count, rotation, curve, wear).
  - The starburst's lens is an ideal one, fully open at f/2 and wider. Its pupil is the round stop with the
    blades intruding (clear stop) and the starburst's own obstacles. Its diffraction is |FFT|^2 of that pupil; one transform
    serves every wavelength, scaled by it. Past the FFT's reach it carries on to the frame's edge as measured tails: a
    1/r^3 baseline per direction (2048 directions), and rays as constant-width lines falling as 1/r^2, pixel-averaged as
    the near part is. Each wavelength hands over from the table to its tails at its own reach (from 80 to 95% of it), so a
    streak's rainbow part runs on into its tail without a seam. A bent scratch or a curved hair throws a fan of streaks,
    not one line: fans go into the baseline (light per area falling as 1/r^3, as a fan's does), and only narrow peaks are
    drawn as rays.
    Edges are drawn with a cubic B-spline ramp, so rays along the raster's rows and columns aren't dimmed by aliasing.
    The table is 2048 across on the GPU and the CPU alike, so a CPU farm render matches the GPU session it was tuned in.
  - The obstacles' streaks **fade at their tips**, as V-Ray's do: the obstacle image has a finite resolution (1024 px over
    the stop, band-limited by a 0.75 px Gaussian), and a streak dies out past about a quarter of its pixel frequency. The
    tails know which part of each ray is the obstacle image's (a second transform without it) and fade only that part, as
    the image's resolution does; the blades' rays carry on as lines. Grey tips are right: far out every wavelength's streak
    overlaps, so the colour is only near the core. A very bright light still shows its streaks a long way out, as in a
    photograph: they fall about 50x faster than a line by twice the fade radius, but 7 stops over is a lot of light.
  - Its blur, per band (6 bands, 440-690 nm): a glow (spherical aberration, shrinking as the cube of the opening) and a
    colour fringe (axial colour: a violet halo, a little red, shrinking as the opening), both fixed at 0.5. (They were knobs
    until the knob review: at f/8 and f/16 neither changes the image at that strength.) It is refocused as a photographer would
    (the most green light within 10 um of the centre), so the glow is a bright core in a soft halo, not a disc with a
    bright rim. That spot spreads the diffraction band by band.
  - Wide open the round stop gives a solid round glow. Stopping down lets the blades' edges through as rays (even blades: as
    many rays, odd: twice as many) and the glow shrinks.
  - **intensity** and **size**: 1 = physical. Size spreads the diffraction (rays, rainbow fringes, the obstacles' streaks
    and halos) the way V-Ray's glare size does. The glow stays its own few pixels, so a big glare keeps thin streaks. V-Ray's
    obstacle examples look like size 10-20 at HD: at size 1 a bold stroke's streak is only a few pixels long wide open.
  - **Starburst obstacles**, its own (after V-Ray's obstacle images):
    - **dust**: specks about 1% of the stop across, up to an eighth of the glass at 1. The light a speck blocks goes into its
      halo, so this is denser than the Aperture tab's real-lens dust.
    - **scratches, smear, hairs**: as the Aperture tab's.
    - **strokes**: long straight strokes across the glass in three or four directions. Each throws a thin streak at right
      angles to it.
    - **crack**: four long straight runs whose width swells along the break, a few slivers and a finer branch.
    - one **seed (0-10)**, and **rotate** (turns the marks, not the blades).
![Starburst](ref/card_starburst.png)

![The starburst's obstacles at size 1, 5 and 20, wide open and f/8](ref/starburst_obstacles.png)

- **Pixel diffraction (grid flare)**: the sensor as a reflective diffraction grating, exactly `tools/microlens_diffraction.py`.
  The orders travel to a reflector and back, and land as images of the aperture 2L/N across. The knobs are:
  - pixel pitch (and y pitch),
  - microlens depth, photodiode fill and reflectance, wiring reflectance,
  - orders,
  - reflector: plain glass (Fresnel of the lens's last surface) or an IR-cut filter (red),
  - reflector distance (0 = the lens's back focus),
  - cat's eye toward the edge.

![Veil](ref/card_veil.png)

![Pixel diffraction](ref/card_pixel_diffraction.png)

![Pixel diffraction at four settings](ref/pixel_diffraction_grid.png)

**Pairs tab**: every ghost on its own switch. **Quality tab**: preview, GPU / CPU, wavelengths, colour space; the ghosts'
paths and rays; the rays and denoise of the edge flare, the barrel's flares and the matte box flare.

**Aperture Reflection** (off by default; the metal on the Aperture tab): the iris's own metal, reflecting back into the ghosts ("narcissism"). See
below.

**Barrel loops, Lip Ring, Soviet ring** (Barrel tab, in that order; all off by default): light off the lens's own barrel. See below.

**Matte box / barn door flare** (Matte box tab, off by default): light off a matte box's walls, or its barn doors or
flags, in front of the lens. See below.

**Edge flare** (the Edge flare tab, called Body flare before 2026-12-17; off by default, so older scripts render as before): the light the lens
lets into the camera body, bounced off the body's inner walls onto the sensor. A light just outside the frame sends most of
its beam past the sensor into the walls behind the mount; black as they are, they meet it at grazing angles and throw a
flare into the frame at its edge (satin sheen, cyan off the IR-cut filter). On a Helios it comes in two parts as the light
moves out: off the shutter frame (18-20 degrees off axis), then, after a gap where the beam lands on the shutter frame's flat
front, off the walls behind the mount (22-27 degrees). (Called the body flare, or body plume, before 2026-12-14; the knob
names are unchanged, so older scripts keep their settings.) It is BodyFlare's renderer (`src/bf_core.h`,
copied from `nuke_body/src` by `nuke_body/tools/sync_to_ghostlight.sh`; never edit it here), so it gives the standalone
BodyFlare node's image.
- It takes this node's lens, light (position, size, colour, exposure), iris (f-stop, blades, rotation, curve, wear, seed),
  coatings, film back, wavelengths, colour space and hood: nothing to match by hand, and the ghosts' units.
- **edge flare** (on / off), **solo**, **gain** (renders nothing) on the GhostLight tab; **sensor height** (the shutter frame sits just outside it).
- **Walls:** finish (satin black, matte black paint, flocked), texture, roughness (satin), cool / warm.
- **Tool marks (rainbows):** depth, spacing, direction, irregularity (satin).
- **Camera body:** shutter frame, mount to sensor, throat width. (The IR-cut filter: the GhostLight tab.)
- **Quality tab, Edge flare:** rays, denoise. Quality > preview lowers its rays too.
- Fixed since the knob review (each changed the image little or not at all): the texture's seed 0, the throat's height
  30 mm, 6 bounces. BodyFlare keeps them as knobs.
- It renders on the CPU while the GPU renders the ghosts (about half a second an HD frame on an M1 Pro), and is cached on
  its own: a ghost knob doesn't re-render it, a body knob doesn't re-render the ghosts, gain and exposure render nothing.
- Its own layer, **edge_flare** (named body before 2026-12-14), with the layers output. Motion blur: averaged along the light's path, as the ghosts are.
- One tracked light only: per pixel it is off.
- Focus distance doesn't move it: the edge flare is traced focused at infinity (BodyFlare has no focus either).

![Edge flare tab](ref/edge_flare_tab.png)

![Edge flare](ref/card_edge_flare.png)

![Shutter-frame glint](ref/card_shutter_frame_glint.png)

![Edge flare in four camera bodies](ref/gif_edge_flare_bodies.gif)

![Edge flare: alone, and with ghosts and veil](ref/gif_edge_flare.gif)

## Glass Marks

A burst of short rainbow streaks off hairline marks on the front glass (off by default). They slide through the light as it
moves. Settings: the [Scratches tab](knobs/scratches.md).

![Glass Marks](ref/card_glass_marks.png)

![Glass Marks: the light crossing the frame](ref/gif_glass_marks.gif)

### Rear Glass Marks

The same marks on the back glass: long rainbow rays right through the light, others lighting up as it moves (off by default).
Settings: the [Scratches tab](knobs/scratches.md).

![Rear Glass Marks](ref/card_rear_glass_marks.png)

![Rear Glass Marks: the light crossing the frame](ref/gif_rear_glass_marks.gif)

### Bokeh Scratches

Out-of-focus chips and scratches on the front glass, in the shape of the iris, with rainbows that slide through them as the
light moves (off by default). Settings: the [Scratches tab](knobs/scratches.md).

![Bokeh Scratches](ref/card_bokeh_scratches.png)

![Bokeh Scratches: the light crossing the frame](ref/gif_bokeh_scratches.gif)

## The barrel: barrel loops and Soviet ring

Light that enters a lens past the edge of its glass still reaches the film. GhostLight traces two such paths
(`src/gl_loops.h`; on / off, solo and gain on the GhostLight tab, the details on the Barrel tab; neither needs the edge flare on). Each is one render that
gives two images, a sharp one and a soft white, each with its own checkbox, solo and gain:

- **Barrel loops**: the barrel's metal, black as it is, mirrors light at a grazing angle, and a round wall throws what it
  mirrors into loops with the light on their edge. The lathe's grooves (**tool marks**, 0.15 mm apart) split them into
  rainbows; **axial streaks** break them into beads; **metal** picks the faceted ring in front of the first element, the walls
  between the elements, or both; **satin** (default 0.4 um) is how rough the metal is: the rougher, the less light stays in
  the loops.
- **Soviet ring** (the big ring of a Helios; called the front bevel ring before 2026-12-14): the edge of the front glass is
  ground to a narrow bevel (44 degrees, 0.6 mm wide). Light that enters there goes through a ring-shaped prism and is bent by nearly one angle all round (about 16 degrees on a Helios), so it
  lands as one large ring centred on the light, dark inside, red on its inner edge and blue on its outer. The retaining ring covers
  all but a hair of the bevel, so a degree off axis the ring is a sharp half, a C facing the frame's centre that swings round
  the light as it passes the centre. How soft it is, is the grind's. The **bevel** menu:
  - **ground (smooth ring)**: even, softly edged.
  - **scratches across the bevel**: fine scratches from the edge inward (20 um apart) spread the light around the ring: wider,
    brighter, white in the middle.
  - **ring size** is the bevel's angle: steeper = larger.
- **Soft white** (one in each section): what the ground bevel, or the rough metal, scatters instead: a wide, soft glow with
  a dark hole near the light. It works on its own, with its section's sharp image off. The bevel's soft white is gone by
  f/4 on a Helios: stopping down blocks the light that enters at the glass's edge.
- **soft white tool marks** (in each section of the Barrel tab, 0 to 1, default 0 = as released): dissolves the soft white from an even glow into
  thousands of tiny rainbows, each pointing back at the light. The rough
  metal's and the ground bevel's scatter as fixed facets 30 um across, each traced exactly from the light at three
  wavelengths, so the texture holds still as the light moves; the node keeps the glints and their smooth equal apart and
  adds glow + m x marks, so moving the slider renders nothing (above 0 the first render also traces the facets).
- **Gains, and switching a soft white while its section's sharp image is on, render nothing.** Four layers with the layers
  output: **soviet_ring**, **soviet_soft**, **barrel_loops**, **loops_soft**. (Before 2026-12-14 one soft white switch
  served both, with layers bevel_ring, metal_loops and soft_white; scripts saved with that switch on need the two new
  ones turned on.)
- They follow this node's lens, light, f-stop, blades, focus, coatings, film back, hood and IR-cut filter, in the ghosts'
  units; motion blur carries them. One tracked light only: per pixel they are off.
- On the CPU, while the GPU renders the ghosts: the loops in one to two seconds, the ring in under one, for an HD frame on an M1
  Pro. **rays** trades time for grain; Quality > preview lowers it.

What is measured and what isn't: a patent gives a lens's glass, not its barrel. The bevel's angle and width were fitted on a
Helios 44-2; other lenses get the same bevel on their own front glass. The
metal's facets, its roughness, its marks and the bevel's two finishes are estimates.

![Barrel loops](ref/card_barrel_loops.png)

![Barrel loops: alone, and with soft white and veil](ref/gif_barrel_loops.gif)

![Soviet ring](ref/card_soviet_ring.png)

![Soviet ring: alone, and with soft white and veil](ref/gif_soviet_ring.gif)

### Lip Ring

A ring centred on the **lens**, not on the light: a dark disc in the middle of the frame and, outside it, a band of radial
rainbow fibres, brightest on the side toward the light. It comes from a turned metal **lip** just in front of one element
that cuts a little into the beam. A point of the frame sees the lit lip only through the part of the lens the lip cuts off,
so the flare lives outside the circle where that vignetting starts:
- the disc **grows as the iris closes**, takes the iris's shape, and fills in as it opens;
- its edge is **pulled toward the light** as the light moves off axis;
- the lip's **lathe marks** (25 um apart, under satin black paint) split it into radial rainbow fibres.

On the GhostLight tab: **Lip Ring** (on / off), **solo**, **gain** (renders nothing); on the Barrel tab, **lip size**: the lip's opening as a share of the glass behind it (default 0.83). A smaller lip cuts in sooner, so the
disc is smaller and the ring comes nearer the centre. Lenses that barely vignette (most fast primes: the Helios, the Cooke
Speed Panchro) show little at 0.83; lowering it to 0.6-0.7 brings the ring in. One image (the fibres and their soft glow together), the layer
**lip_ring**. Same rays, denoise and preview as the ring and loops; same lens, light, iris, focus, coatings, hood and
IR-cut filter; motion blur carries it; one tracked light only (off per pixel); CPU, about 5 s for a 1440 x 848 frame at 4
million rays on an M1 Pro.

What is measured and what isn't: it was fitted on the Vivitar Series 1 28-90 @ 28.6 (the development build's menu), where
the lip sits after the widest air gap in front of the iris, at 0.83 of the clear aperture of the glass behind it. **On other lenses the lip's place is INFERRED** by the same
rule (the widest air gap between two elements in front of the iris that has room for a lip at its edge; behind the
iris if none has), and **its finish is
ASSUMED** (25 um marks 0.9 um deep, chatter, satin paint streaked along the axis).

![Lip Ring](ref/card_lip_ring.png)

![Lip Ring: alone, and with ghosts and veil](ref/gif_lip_ring.gif)

## Aperture Reflection

Stopped down, most of the light that enters a lens hits the iris. On many vintage lenses the blades are bare or worn metal, so
some of it comes back off them, off a glass surface, and through the opening to the film. Every such path is traced like a
ghost, with the metal as one of its two mirrors: light off the front of the blades and a front surface, and light off a rear
surface and the back of the blades. On film the blades appear, blurred or nearly sharp depending on the lens, and their
surface runs through the ghosts.

- **The blades are solid.** Each is its own plane, leaning on its neighbour by its thickness (0.08 mm), so each throws its
  reflection a little elsewhere; each hides part of the next and shades it at the seam; a fixed plate sits behind and in front
  of them (0.35 mm). Their edges are the opening's: f-stop, blades, rotation, curvature and uneven blades shape the ghosts,
  the starburst, the edge flare and the barrel alike.
- **The surface is a bump map**: grain, brushing along the blade and scratches, as heights whose slopes turn the light. Fine
  grooves and the blades' edges also spread it by wavelength (diffraction); the glass it then passes splits it (dispersion).
- **With the f-stop**: nothing wide open, where the blades are out of the beam. A stop or so down, a thin sliver of blade
  catches the light, and slivers show the most rainbow: one colour on each edge, nothing in between to add back up to white.
  From f/5.6 there is wide metal, mostly its own colour, with the blades' pattern in it.
- **gain**: 1 = the metal's own brightness next to the ghosts. It renders nothing.
- **metal**: black paint (dim, soft), blackened steel (dark satin), worn blades (the same, a quarter rubbed down to steel: the
  default), blued steel, bare steel (brightest, sharpest).
- **metal wear**: how strong the bump map is. 0 = clean metal, 1 = a used lens. **seed**: another set of scratches.
- Its own layer, **aperture_rings**, with the layers output. Motion blur carries it.
- For the xy position source and for grouped lights (the brightest 64 groups); not with the anchor grid.

What is measured and what isn't: the paths, the glass and the blades' reflectance (thin films of magnetite on iron, from
rounded tabulated constants) are physics. The blades' thickness, the plate's distance, how satin each finish is, the share
worn to steel and the scratch pattern are estimates.

![Aperture Reflection](ref/card_aperture_rings.png)

![Aperture Reflection](ref/aperture_rings.png)

The Helios 44-2 with aperture reflection on, at six f-stops and one exposure: a light in the frame (upper row of each pair), and above
it with the edge flare at 1/50 (lower).

## Hood and matte box

A light outside the frame loses the part of its beam a hood shadows, and with it every ghost that part would have made. The
opening sits **depth** mm in front of the front vertex and is as wide as the front element plus what the frame's edges
sweep across that depth (`R0 + depth * tan(atan(s) + clearance)`, `s` the steepest slope of a frame-edge light seen from the
lens), so a light in the frame is never touched. **round hood**: a circle at the steepest slope overall, cut for the
corners, so a light beside the frame (not past a corner) is barely touched. **matte box**: a rectangle at the steepest
slopes across and up, flagged to the frame's edges: it cuts within a few degrees. **clearance** moves the opening further
out, in degrees seen from the lens.

- The maths (first written for BodyFlare): a ray launched at (u, v) on the front disc, travelling (tX, tY,
  tz), passes if (u - tX/tz depth, v - tY/tz depth) is inside the opening. In GhostLight it is part of the trace
  (`dev/gen.py` patches it into `src/gen/gl_trace*.inc`), so the CPU backend, CUDA, Metal and the older CPU renderer all
  apply it: the direct beam and every ghost's launch, clipped like the launch disc (and on the GPU's ray mesh as a margin,
  so a cut edge is antialiased like a rim's). The aim (where the light is) doesn't see it.
- `src/gl_hood.h` holds the maths for CPU code (the standard library only): `Hood`, `hoodMargin` / `hoodPasses(u, v, tX,
  tY)`, `hoodOpening` (the sizing), `fitHood` / `setHood` (the frame-edge fit and its cache). The generated trace carries
  the same expression for the GPU kernels; `tests/hood_test.cpp` checks the two cut the same rays.
- The slopes come from aiming lights all round the frame's edge, so distortion counts, and are cached per lens, iris,
  focus and frame. 16 lights a side, and the slope opened 0.2%: on the Nikkor 24's mustache distortion the steepest point
  lies between 6 a side (BodyFlare's first fit), and the aim itself jitters by up to 5e-4 of the slope from one light to
  the next, either of which shadowed a sliver (up to 0.26 mm) of the rim for some edge lights.
- The edge flare and the standalone BodyFlare node use this same fit and test (`bf_core.h` calls
  `fitHood` / `hoodPasses`), so the ghosts and the edge flare are cut by one opening.
- The pixel diffraction and the veil dim with the direct beam (the hood is in it). **The starburst is not clipped**: it has
  its own ideal lens and no launch disc (lens-agnostic, by design), so a light behind a box keeps its full starburst.
- Hood 'none' renders exactly as before (depth and clearance then change nothing).

![hood](ref/hood_matte_box.png)

## The matte box and barn door flare

Soft bands of light along the frame's edges that slide with the light, sometimes rainbow (a matte box); or bright
out-of-focus bars at the left and right edges, brightest with the light near the middle of the frame (barn doors swung in;
flags: top and bottom). Both are the light catching walls in front of the lens, seen by the lens far out of focus where
the walls cut into the edge of each pixel's beam (`src/gl_walls.h`). A wall seen on the frame's right is lit by a light on the left.

- **matte box / barn doors** (on / off), **solo**, **gain** (renders nothing) and **preset** on the GhostLight tab. The
  presets are generic, not tied to a lens: matte boxes for wide, normal and long lenses (24-150 mm); barn doors for wide
  (opened out), normal and long (closed in) lenses; top and bottom flags; and matte boxes with machined walls (rainbows),
  lathe-cut walls (rainbow copies) or gloss black walls; side streaks, soft sides, narrow bands; and walls
  leaning in, lit from outside the frame. Editing a detail sets it to custom.
- **Matte box tab: walls** (matte box; barn doors, left and right; flags, top and bottom), **cut-in** (how far into the
  picture the walls or the doors' tips reach, as a share of the way from the frame's edge to its centre: where the band
  sits), **wall angle** (degrees the walls open outward: 5-12, as on real boxes, fades out as the light leaves the frame;
  0 stays lit a good way outside; below 0 lights up only from there), **depth** (the box's length, mm), **flags / doors** (a matte box's flags, or the doors' length, mm), **finish** (flocked
  black, satin black, gloss black, machined along or across the walls).
- **rainbow streaks**, **rainbow dots** and **seed** (off by default): fine tool marks on the walls. Streaks fill the whole wall with
  sharp rainbow lines that slide with the light; dots are single marks, each an out-of-focus disc with a rainbow inside.
- **The walls are placed from the lens's own beams, wide open** (stopping down slides the bands outward, as on a real box): a wall's front edge sits where the beam of the pixel (1 - cut-in) of
  the way out passes, so a preset fits any lens, anamorphics included (their visible edge is found first: 40B's own rims
  cut the frame at 0.89 across).
- **Flags matter at the extremes.** A bare box lit by a light past ~55 degrees off axis keeps a bright strip by its front
  edge: the near wall's shadow across the far wall, held up by the paint's matte share. Real ones fade in from the edge and
  are gone well off frame; flags opened out along the frame edge's rays plus
  a flocked inside do that (the far end's glow 340 -> about 1, unchanged in the frame), so they are the default.
- Each wall reflects as a black finish does: the part smooth at that angle and wavelength mirrors (Schlick, black paint),
  machining marks split it into grating orders, the rest scatters into a rough lobe, and a matte share (0.5 % flocked, 3 %
  satin) as Lambert, aimed at the front glass. Rays start on the walls from the light, bounce up to four times inside the
  box, then go through the real lens (`gl_loops.h` walk(): the same glass, iris, focus, coatings and units as the ghosts).
- The same rays every frame, so the grain stays on the walls instead of crawling in a pan. **Quality tab:** rays (16
  million by default, about 4 s an HD frame on an M1 Pro; 8 million left 30% grain against 64) and denoise (2.5 px on the
  mirror share, three times that on the soft). Quality > preview lowers the rays.
- Its own layer, **matte_box**. Motion blur: averaged along the light's path. One tracked light only (off per pixel).
- **Barn doors**: the box clears the frame (its walls at the beam of the pixel 0.95 of the way out) and its doors swing
  from its front edge to where **cut-in** says, so only the doors cut in. The lit door is the one across from the light
  (a light on the right lights the left door; flags: a high light lights the bottom one). Satin doors lit at a grazing angle
  also show a sharp mirror image of the light, as real ones do. (The flocked finish is satin's with a darker matte share:
  it keeps the same mirror, though real flock would dim it too.)
  Barn doors that only clip the edge of the frame's beams are very sensitive to where they sit: 3.5 mm moved 40B's bars
  from 0.9% to 3.8% of the beam, so **cut-in** (or gain) is the knob to set by eye.
- It doesn't cut the ghosts, and the plate isn't darkened where the walls cut in: set **hood** to matte box for the cut.
- The light is at infinity, as for the rest of the node.

What is measured and what isn't: the finishes and the presets' sizes are ASSUMED (typical boxes, not measured ones).

![Matte box flare](ref/card_matte_box.png)

![Matte box flare: alone, and with veil](ref/gif_matte_box.gif)

## Six imagined Helios lenses

Original designs, not production lenses: two 50s from the Helios 44's layout, four 24s from a Zeiss retrofocus patent (US 3,958,864).

| | |
|---|---|
| ![Helios 50mm f1.4 - Imagined A](ref/gif_imagined_50a.gif) | ![Helios 50mm f1.4 - Imagined B](ref/gif_imagined_50b.gif) |
| ![Helios 24mm f1.4 - Imagined A](ref/gif_imagined_24a.gif) | ![Helios 24mm f2 - Imagined B](ref/gif_imagined_24b.gif) |
| ![Helios 24mm f2.8 - Imagined C](ref/gif_imagined_24c.gif) | ![Helios 24mm f2 - Imagined D](ref/gif_imagined_24d.gif) |

## The projector anamorphics

Ten original anamorphic lenses, 25-150 mm, one per focal length: in each, the glass of a projection anamorphoser from a
patent sits in front of a taking lens, spaced and focused as one lens (tools/anamorphic_design in the development tree,
round 1). The units: Schneider projection anamorphosers (US 6,310,731; US 6,512,636, with its rear vertical cylinders),
a Schneider 2x projection attachment (DE 10 2013 102 910) and Chretien's Hypergonar (US 1,962,892). The taking lenses:
Canon designs from patents (35 f/1.8 US 2,854,890; 85 f/1.5 JP S27-5233; FD 50 f/1.2L and New FD 50 f/1.4), the Biotar
85 f/1.4 (US 1,786,916) and Helios-style primes designed for this node. A "line plate" is a powerless cylinder meniscus
between unit and prime that draws a vertical (or horizontal) line through the light. They are designs, not production
lenses: the glass is REAL, the assembly is DESIGNED. Their lens data is uncoated; the coatings they were shown with are
in the table (set **coatings** and **seed** to match).

| Preset | Squeeze | Wide open | Front unit + taking lens | Extra | Shown with |
|---|---|---|---|---|---|
| 25C | 1.97 | f/2.8 | Hypergonar + Helios-style 24 f/2 | | Helios, seed 0 |
| 32B | 1.75 | f/1.8 | Schneider projection + Canon 35 f/1.8 | a horizontal-line plate | Canon FD, seed 2 |
| 40B | 2.05 | f/1.2 | Schneider digital projection + Canon FD 50 f/1.2L | rear vertical cylinders | Canon FD, seed 3 |
| 50C | 1.97 | f/1.34 | Hypergonar + Helios-style 50 f/0.95 | | Helios, seed 2 |
| 65C | 1.92 | f/2 | Schneider projection + Biotar 85 f/1.4 | | Helios, seed 4 |
| 75B | 1.92 | f/1.5 | Schneider projection + Canon 85 f/1.5 | | Canon FD, seed 5 |
| 85C | 1.99 | f/1.7 | Schneider 2x attachment + Helios-style 85 f/1.2 | | Helios, seed 0 |
| 100C | 1.99 | f/1.7 | Schneider digital projection + Helios-style 85 f/1.2 | rear vertical cylinders | Helios, seed 4 |
| 135B | 2.01 | f/1.5 | Schneider projection + Canon 85 f/1.5 | a vertical-line plate | Canon FD, seed 2 |
| 150B | 1.98 | f/2 | Schneider digital projection + Canon New FD 50 f/1.4 | rear vertical cylinders | Canon FD, seed 7 |

Each is also in the repository's lens library (`lenses/experiments/ProjectorAnamorphic_*.lens`), so GhostLight's engine
and Designer can load it.

## Speed

What a frame costs, and what is kept between frames (on the node's first Op, which Nuke keeps for the node's life, so every
frame and view shares it):

| | Recomputed when |
|---|---|
| Ghosts | anything that moves or reshapes them changes: light, lens, f-stop, iris, marks, rays, wavelengths, format |
| Near field (marks and ringing in the ghosts) | the iris or marks change |
| Starburst (the FFT and its blur) | the f-stop, blades, its own lens, its own marks, size or the format change: never when the light moves or the lens prescription changes |
| Grid flare, veil kernels | their own settings, the iris or the format change |
| Exposure, ghost gain, starburst intensity, grid-flare gain, veil gain | never: applied as rows are served |

Set `GHOSTLIGHT_TIMING=1` in the environment before starting Nuke and every stage's time is printed in the terminal, with the
device that rendered it.

At 640x480 on an M1 Pro (Metal), Super-Takumar (fitted) wide open, starburst and ringing on, the light moving each frame:

| | 2026-12-02 build | Now |
|---|---|---|
| GPU, light at (0.72, 0.68), f/1.4 | 0.9-1.0 s a frame | 0.47-0.53 s |
| GPU, dusty aperture | 0.9-2.8 s | 0.47 s |
| GPU, light centred, f/4 | 0.19 s | 0.10 s |
| CPU, f/1.4 | 16-19 s, no marks in the ghosts | 5.6-6.6 s, marks included |
| Exposure or a gain changed | a full render | nothing rendered |
| Per pixel, preview fast / fastest | (anchor grid: about a minute) | 0.4 s / 0.1 s (grouped lights) |

The **paths** knob, measured on the development build's nine patent anamorphics at f/2, light in the top-left third, 3 m focus, 1080 lines (2x: 1291 x 1080
squeezed; 1.33x and 1.5x: 1920 / 1720 x 1080), M1 Pro: 1.1-1.9 s a frame at 48 paths, 3.0-5.4 s with every path (400-1,266).

A recent NVIDIA card should be faster than the M1 Pro; nothing here has measured one.

![aperture presets](ref/aperture_presets.png)

## Per pixel at 2K / 4K, and the overnight tests

`docs/per_pixel_options.md` lists ten ways to turn an image into flare at 2K and 4K, from exact (hours a frame) to fast, and
says which use ML and how.

`dev/overnight.py` scores any setting against the exact every-pixel reference. It records light kept, relative error, PSNR,
correlation and time in a CSV, with pictures. On Linux:

```bash
cmake -S . -B build-linux -DGHOSTLIGHT_TOOLS=ON -DGHOSTLIGHT_TOOLS_ONLY=ON && cmake --build build-linux -j
python3 dev/overnight.py --render build-linux/ghostlight_render --plate shot.exr --out overnight/ --res 4k --fno 4
```

## How it works

| File | What it is |
|---|---|
| `src/gl_frame.h` | A whole frame: groups sources, solves their directions, renders ghosts and scatter. |
| `src/gl_core.h` | The tracer, and the older CPU renderer kept as the tests' independent reference (validated against `tools/raster_render.py`). |
| `src/gl_cuda.cu` | The CUDA backend. |
| `src/gl_cpu.cpp`, `src/gl_cuda_emu.h` | The CPU backend: `gl_cuda.cu` compiled again for CPU threads (C++20). |
| `src/gl_metal.mm` | The Metal backend. |
| `src/gl_aperture.h` | The aperture and the near field. |
| `src/gl_starburst.h` | The starburst: the on-axis pupil's FFT, its tails, the lens's own blur, the drawn obstacles. |
| `src/gl_scatter.h` | Grid flare and veil. |
| `src/gl_rings.h` | Aperture Reflection: the metal's finishes, their scatter, the ring paths. The blades and their surface are in the generated trace (`dev/gen.py`). |
| `src/gl_hood.h` | The hood / matte box: its opening, the frame-edge fit, and the pass test CPU code shares with the trace. |
| `src/gl_loops.h` | The Soviet ring and the barrel loops, each with its soft white, and the Lip Ring (CPU) |
| `src/gl_walls.h` | The matte box / barn door flare: walls in front of the lens, placed from the lens's beams; presets (CPU) |
| `src/bf_core.h`, `src/bf_presets.inc` | The edge flare (BodyFlare's renderer, CPU). Copies of `nuke_body/src`'s: edit them there, then `nuke_body/tools/sync_to_ghostlight.sh`. |
| `src/GhostLight.cpp` | The node. |

- **The optics are generated, not rewritten.** `dev/gen.py` writes the one ray trace (from the Blink node's validated
  `kernels.py`) for C++, CUDA and Metal. In this copy the generated files (`src/gen/`) come ready-made: `dev/gen.py`
  runs in the development tree, next to the Blink node.
- **GPU ghosts.** For each light, ghost and wavelength, the GPU traces a ray mesh over the part of the front element that
  survives. Each mesh triangle carries its share of the light over its area in pixels. Rims and iris are cut per pixel. Cells
  too thin to draw are splatted, and cells with a ray that died inside the lens are re-traced. Metal uses the hardware
  rasteriser; CUDA has its own, in which triangles over 256 px get a thread block each.
- **Near field.** With collimated light, the Collins integral from the iris to the sensor is a Fresnel transform over
  z = B / M. That is computed per ghost and iris crossing, and the GPU keeps a stack of |Fresnel transform|^2 slices.
- **Scatter is shift-invariant.** Per pixel it's an exact FFT convolution (cuFFT / MPSGraph). A moving light just re-samples a
  kept kernel. The starburst's |FFT|^2 is summed into blocks on the GPU before it comes back, as long as a pixel still spans
  8 blocks: the table that comes back is 1-16 MB, not 256.
- **Where a ghost's rays come through** is found first by a probe grid over the front element: 6 probes across the
  entrance pupil's narrow way (40-128 a side). A ghost found on fewer than 6 probe columns or rows is probed again, close up,
  over its own box (24 a side, growing the box where the ghost runs off it), up to 5 times. Its mesh is then sized from what
  the close looks found. On a cine zoom (front element 114 mm, pupil 6.6 mm) most ghosts come through a sliver a millimetre
  or two wide, which the first grid sees on one probe or none.
- **A ghost's mesh** is no finer than about 1.5 px a cell over its size on the sensor, and no finer than **rays** allow.
- **Where the light is.** The light's pixel is turned into a direction by solving for where the lens lands its direct
  beam. Past the lens's field no direct light gets through, and near the edge only a sliver does, so that solve kept a
  guess or jumped (a matte box flare that shook at the extremes, a Cooke zoom's soft white that jumped every few frames).
  Since 2026-12-17 an answer that doesn't check out is replaced by the chief ray walked out to the pixel, and past the
  frame continued smoothly from it (monotonic, left / right symmetric, under 0.07 degrees of jitter). A light outside the
  frame is probed on a 128-a-side grid, so a ghost coming through a sliver of a wide front glass doesn't blink from frame
  to frame. `GL_ROBUST_AIM=0` gives the older solve, for tests.

## Validation

`./build.sh test` (Mac) runs all of these. Some were measured on lenses of the development build's longer lens menu (more patent primes, and patent anamorphics such as the Sirui, Cooke, Zeiss, Caldwell and Atlas) that this copy doesn't carry: on this copy the tests that need one of those lenses say "skipped".

| Check | Result |
|---|---|
| CPU core vs `tools/raster_render.py`, 8 cases | energy 0.9998-1.0000, display correlation 0.9994-1.0000 |
| GPU ghosts (Metal) vs the CPU renderer at 360 rays, 6 cases | energy within 0.12%, correlation 0.9968-0.9999 |
| **CUDA backend**, run on the CPU through `src/gl_cuda_emu.h`: the same ghost, per-pixel and near-field tests | the same results as Metal; same frame as Metal: energy 0.999998, correlation 0.99999 |
| **CPU backend** vs Metal at 640x480, dust and scratches, ringing on | energy 0.9997, correlation 0.99998; the dust shows (correlation with a clean aperture 0.993) |
| **CUDA backend compiled for NVIDIA** with LLVM (`tests/check_cuda.sh`): sm_70, 75, 80, 86, 89, 90 + host code | compiles, 10 kernels |
| Starburst (glow and fringe 0) vs the exact Fraunhofer pattern of the blade polygon, 7 cases (f/4-f/16, 6-9 blades, rotated, size 2.5) | near part: light 1.004-1.008, log correlation 0.9987-1.0000; tails to 200 px: light 0.96-0.99 |
| Starburst wide open, 7 settings (wide open f/0.95-f/4, glow 0-2, fringe 0-2, 5-9 blades) at a 4K back | a solid core: falls from the centre every way, round within 9-22% |
| Starburst through 5 lens prescriptions (Helios, Takumar, Canon Dream, Nikkor, Sirui anamorphic), same settings | identical (largest difference 0) |
| Starburst rays at f/16, 5-9 blades | 10, 6, 14, 8, 18 rays (odd blades twice) |
| Starburst tails with obstacles vs a 4x larger FFT (strokes, crack, dust, scratches, hairs, all; wide open, f/5.6, f/8; size 1-20) | strokes, crack, dust, all: light within 0.2-7% out to 400 px; blades 0.2%; scratches alone 1.00-1.11x, at size 1 f/8 1.17-1.24x past the table's reach (was 1.39-1.46x) |
| Starburst build, n = 2048 (M1 Pro) | 63 ms on Metal, 80 ms on the CPU; with every obstacle 135 / 172 ms; then its kernel: 4-160 ms wide open (size 1-20), up to ~0.5 s at size 20 stopped down (only when a starburst knob changes) |
| Grid flare vs `tools/microlens_diffraction.py`, 3 cases | correlation 0.995-0.999, light 1.0000-1.0001 |
| Ghost ray matrices vs real rays, 4 lenses incl. anamorphic | size within 0.2% |
| Near field vs Fresnel's integral at a straight edge, and a disc's centre vs theory | rms 0.2-0.8%; within 0.03 of 4 |
| Per pixel: one bright pixel vs one light | identical (1.00000) |
| The nine patent anamorphics, whole frame (light 1/6 in from the top-left corner, 3 m focus), GPU vs the CPU renderer at 360 rays | light within 0.3%, correlation 0.9993-0.99995 |
| A ghost through a 1.2 mm sliver of the Cooke zoom's 114 mm front element (S15 > S8), GPU and CPU backends vs the CPU renderer | light 0.998; was 0.84 before the close-up probe (2026-12-08), ragged, its tips cut off |
| Anamorphic focus at the Cooke zoom patent's own refocus position (1965 mm) | each meridian's plane as `dev/focus_model_check.py` found against the refocused patent lens |
| Hood and matte box, 250 mm deep (`tests/hood_test.cpp`): lights 41 a side round the frame edge, 10 lenses (Nikkor 24 mustache, Vivitars, 4 anamorphics incl. the Cooke zoom) | never shadowed: every edge ray clears the opening by 0.03-0.44 mm (4 of the Cooke zoom's 164 edge lights left out: their aim solve fails, with or without a hood) |
| The same edge lights rendered with a round hood and a matte box vs none, GPU and CPU backends, 3 lenses | as without a hood: light within 7e-9, any pixel within 2e-6 of the peak (re-render noise) |
| The matte box's walls (`tests/walls_test.cpp`), 3 lenses: the light leaving the frame | the bands only fade: 13-17% of their peak 8 deg outside the frame, under 2% at 40 deg |
| Helios, sun 3 deg beside the frame: ghost light kept | round 60 mm 0.976, matte box 60 mm 0.837, 120 mm 0.570; deeper boxes 20 / 40 / 80 / 160 / 250 mm keep 0.960 / 0.909 / 0.750 / 0.406 / 0.079 |
| Helios, 6 deg beside, round hood and matte box 60 mm: CPU backend and the CPU renderer vs GPU | CPU backend energy 1.00000, correlation 1.000000; CPU renderer within 0.43%, correlation 0.996-0.997 |
| `src/gl_hood.h`'s `hoodPasses` vs the generated trace, 3 lenses x 2 types x 4 depths, rays up to 26 deg off axis | the same rays cut: 107,350 rays through the lens, 7,935 shadowed, 0 differ |
| Under a hood: dots and veil vs the direct beam; the starburst | dots and veil keep the direct beam's share (0.8936 = 0.8936); starburst identical |
| Hood openings, GhostLight vs BodyFlare | the same fit (`gl_hood.h`), so the same opening; BodyFlare's own (6 a side) was 0.02-0.43 mm narrower |
| hood none vs the release before it: 8 frames x 3 layers on the CPU backend run single-threaded | byte-identical; on Metal, within re-render noise (its float adds land in a different order each run) |
| The plugin inside Nuke's own `libDDImage`: 12 renders (incl. a matte box 60 mm, 6 deg right), gains, motion blur | matches the renderer to 2e-6 |
| Aperture Reflection, Helios f/8, metal a perfect mirror, glass uncoated (`tests/rings_test.cpp`): all the light the metal returns to the frame, vs a separate numpy tracer with no GhostLight code | 0.2218 of the direct beam there; 0.2225 a ray at a time, 0.2223 GPU, 0.2223 CPU |
| The bump-mapped metal, GPU vs CPU backend, f/2.8 and f/8 | correlation 1.00000, energy within 0.02% |
| Aperture Reflection over 66 renders (f/2 to f/22, 0 to 15 blades, every third lens, all five metals, previews) | every pixel sound; no light below zero (checked in XYZ: saturated slivers are out of Rec.709's gamut, so one channel there can be negative) |
| Metal light / ghost light, Helios, a light in the frame | f/2 0.0002, f/2.8 0.18, f/5.6 2.3, f/8 5.8 |
| Aperture Reflection off vs the source before them: ghosts, starburst, body flare, 3 cases | identical within re-render noise (2e-6 of the peak) |
| Aperture Reflection inside `libDDImage`: on = the node without + the metal's light x gain; gain renders nothing; motion blur | 1.1e-6; 1 ms; the metal's light kept to 0.1% |
| Soviet ring, the barrel's shade (`tests/bevel_shade_test.cpp`), Helios f/2 seen whole | on axis whole and centred (0.3% of its radius); 3 degrees off axis a sharp half: 55% of the light left, its centre 0.58 of the radius toward the axis (a half ring's: 0.64) |
| Steadiness (`tests/aim_test.cpp`), every built-in lens, a slow pan at 4K out to 3 frame widths | the light's direction wobbles at most 0.002 px in the frame, 0.07 px outside it |
| Soviet ring (then the front bevel ring; before the barrel's shade) vs a separate tracer (any surface may follow any other), Helios, both finishes x 2 lights | the ring's and the soft white's light within 9%, all of it two definitions of the direct beam (coatings 4%, where its edge is clipped 4%); 0.6% left |
| Barrel loops vs that tracer, satin 0.25 and 0.6 um | loops and glow within 5% |
| Soviet ring, barrel loops and their two soft whites inside `libDDImage`: on = the node without + each x its gain; soft white switches and gains; all on with gains 0, and all off; per pixel; hood + focus; motion blur | 5.7e-8; switching a soft white and the gains 1 ms (first frame 1.4 s); off = to the bit; energy 0.997 |
| Every element's checkbox and solo inside `libDDImage`, Helios, at two lights (in the frame at f/2; just right of it at f/4), all ten on: the layers add up to the frame; each solo = its own layer; three solos add; clearing them = the frame; each checkbox off = the frame less its layer; a solo shows an unchecked element; every element shows at one of the lights | layers 1.2e-7; each solo to the bit, 2 ms (no render; the full frame 3.6-9.6 s); cleared to the bit; checkbox off 3e-7 of the frame; unchecked solo 2e-7 |
| Ring and loops on every lens of the menu x 3 light positions | no bad pixel; slowest 1.1 s |
| Lip Ring (C++, `gl_loops.h`) vs its Python prototype, Vivitar 28-90 @ 28.6, f/2.9 and f/3.74 | dark disc 227 / 274 px (prototype 223 / 271, on a 720-px frame); the loops and Soviet ring unchanged by the lip's code (old vs new 2e-7, thread order) |
| Lip Ring inside `libDDImage`: on = the node without + the lip x gain; gain renders nothing; solo; a smaller lip lets light nearer the centre; off, and per pixel, = before | 4.5e-8; gain 1 ms (first frame 1.3 s); solo 4.5e-8; off and per pixel to the bit |
| Lip Ring on every lens of the menu x 2 light positions | a lip found on all 46; finite; no light below zero (a pure rainbow dips one channel below zero, at most 0.6% of the peak: out of the RGB gamut); 10 lenses show none at these two lights at 0.83 |
| Every element's checkbox and solo, as above, with the Lip Ring the eleventh | the same results; the Lip Ring shows with the light just right of the frame at f/4 |
| Body flare tab inside `libDDImage` vs BodyFlare's renderer (`bf::render`, the node's own settings), Helios, sun 7 mm right of the frame | the frame = ghosts + BodyFlare to 1.2e-7 (1.24% of the beam off the walls); its gain and exposure render nothing (1 ms); a ghost knob re-renders only the ghosts (40 ms vs 474); off, and per pixel, the frame is the one without it (difference 0) |
| Body flare under a 60 mm matte box | the ghosts' opening to the bit (33.197 x 25.104 mm); the body flare keeps 0.237 of its light; still = BodyFlare under that box to 3e-8 |
| The standalone BodyFlare node on the shared hood (`gl_hood.h`), hood none, 4 cases single-threaded | byte-identical to its 12-08 release |

## Limits

- **The CUDA backend hasn't been confirmed on an NVIDIA GPU from here**: there's no CUDA on this Mac. It has been compiled for
  NVIDIA and run through a CPU emulation of CUDA, which matches Metal. If the GhostLight tab says it renders on the CPU, the
  build has no CUDA (CMake prints "GhostLight GPU backend: none") or the driver doesn't see a card.
- The starburst is one pattern everywhere in the frame and doesn't follow the lens prescription (by design: a tuned
  starburst survives a lens change). A real lens's pattern would change shape off axis and from lens to lens.
- Marks sit at the iris. The near field is paraxial per ghost; rims don't ring.
- Scratches' streaks past the starburst table's reach come out up to 1.24x as bright as a 4x larger transform gives (a third
  of a stop) at size 1, stopped down; and they turn grey a little nearer the core than the larger transform's, which keeps
  a faint colour banding along a scratch's streak further out.
- The Soviet ring, the barrel loops and the Lip Ring are one tracked light's (off per pixel) and render on the CPU only. The
  front glass's bevel is assumed clear: many lenses have it painted black, which kills the ring. The Lip Ring's lip is
  placed by a rule fitted on one lens; a real lens may have no such lip, or
  several.
- The edge flare is one tracked light's (off per pixel), renders on the CPU only, and its body sizes and finishes are
  estimates for a full-frame mirrorless body with a lens adapter.
- The matte box / barn door flare is one tracked light's (off per pixel) and renders on the CPU only. Its walls are flat and their
  finishes typical, not measured; it doesn't cut the ghosts or darken the plate where its walls cut in (the hood does the
  cut); a light seen mirrored in a wall doesn't bring its own ghosts or starburst with it.
- Aperture Reflection's light reflects once off the iris and once off the glass. Light that goes round again (two more bounces off
  glass, or off the metal twice) is left out: each extra glass bounce keeps a few percent at most. Marks on the glass (dust,
  smears) and the ringing don't show in the metal's light, and the older CPU reference renderer doesn't draw it.
- A hood or matte box doesn't clip the starburst: it has its own ideal lens. A light the hood half shadows keeps its full
  starburst while its ghosts, dots and veil dim.
- The starburst assumes the light is in focus (refocused for its sharpest core); a light the plate has out of focus would be
  a bokeh disc, which this doesn't add.
- At most 64 surfaces, and two-reflection ghosts only (every one of them: up to 2,048 paths).
- Per pixel (many lights) the first probe grid is coarser (2 probes across the pupil, at most 32 a side). On a lens whose
  front element is far wider than its pupil (the Cooke zoom: 114 mm against 6.6) it misses a few ghosts outright: up to 4% of
  the ghost light per light on the zoom (a single light: under 1%); the Caldwell 135 0.5%, the other patent lenses nothing.
