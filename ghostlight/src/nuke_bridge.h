// ============================================================================
// nuke_bridge.h — an OpticalSystem as the GhostLight Nuke node's lens data
//
// The first step of porting the Nuke node's features into the engine
// (ghostlight_nuke/PORT.md). The node's CPU layers (edge flare, barrel loops,
// Soviet ring, Lip Ring, aperture rings, hood / matte box, barn doors) trace
// their own copy of the lens, read from a plain-text "lens data" block
// (ghostlight_nuke/python/ghostlight_cpp/blob.py writes it from a .lens file;
// ghostlight_nuke/src/gl_core.h parseLens() reads it). This writes the same
// block from a lens the engine has already loaded, so the engine and the
// Designer can hand the lens they hold to those layers without the Python.
//
// What carries over, surface by surface: vertex z (the sensor at 0), radius,
// conic, the asphere terms, sphere / asphere / cylinder (and its axis), the
// element roll, the clear semi-aperture, the coating (bare, simple with its
// layer count, artist tint + strength) and the glass after the surface
// (Abbe or Sellmeier). Then the paraxial focal length, wide-open f-number and
// entrance-pupil ratio the node uses, and the ghost paths.
//
// What the node cannot trace is written as a "note" line, as blob.py does:
// tilts and decentres (the node is rotationally aligned but for the roll),
// thin-film "layers" coatings (traced as the simple model with that many
// layers), spectral / angular / Gaussian table coatings (traced bare).
// Inactive (muted) surfaces are refused: drop them before converting.
//
// Plain C++17, no CUDA. Checked against blob.py on every lens in lenses/ by
// ghostlight_nuke/tests/engine_bridge_test.sh.
// ============================================================================
#pragma once

#include <string>
#include <vector>
#include "optical_system.h"

struct NukeGhostPath
{
    int   q;      // first bounce surface (closer to the front), never the stop
    int   p;      // second bounce surface (closer to the sensor), never the stop
    float share;  // its share of all the paths' light on the sensor (0 if unknown)
};

// The node's lens data for `lens`.
//   nominal_fno  the lens's wide-open f-number (its metadata's nominal_f_number);
//                0 = from the paraxial entrance pupil, as blob.py does without one.
//   paths        the ghost paths in the order the node should take them (it traces
//                the first "paths" of the list, 48 by default). Null = every pair
//                of surfaces but the stop, front to back, share 0: correct, but
//                not ranked. The node's own ranking is ghostlight_cpp.rank.rank_all.
//   display_name the name line; empty = lens.name.
// Returns false (and sets *err) if the lens can't be written: fewer than two
// surfaces, no aperture stop, a muted surface, or a Sellmeier glass with more
// than three terms is impossible here (the engine keeps three).
bool nuke_lens_text(const OpticalSystem& lens, std::string& out, std::string* err = nullptr,
                    float nominal_fno = 0.0f, const std::vector<NukeGhostPath>* paths = nullptr,
                    const std::string& display_name = std::string());

// Paraxial focal length, back focal distance and entrance-pupil radius (mm) in one
// meridian ('x' or 'y'), d line, from infinity: blob.py's optics.Lens.paraxial.
// A cylinder's power in each meridian follows its axis and the element roll.
bool nuke_paraxial(const OpticalSystem& lens, char meridian, double& efl, double& bfd, double& ep_radius);
