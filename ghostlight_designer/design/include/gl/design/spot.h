#pragma once

#include <vector>

struct OpticalSystem;

namespace gl::design {

// What to trace. The defaults are the old Designer's spot diagram: F, d and C
// lines, fields 0, 7 and 14 degrees, 4 rings x 8 fans across the front clear
// radius, launched 20 mm in front of the first vertex.
struct SpotSpec {
    std::vector<float> wavelengthsNm{486.13f, 587.56f, 656.27f};
    std::vector<float> fieldsYDeg{0.0f, 7.0f, 14.0f};
    int rings = 4;
    int fans = 8;
};

// One field's spot, on the sensor (z = 0), mm.
struct SpotField {
    float fieldYDeg = 0.0f;
    std::vector<float> xs;
    std::vector<float> ys;
    std::vector<int> wavelength;  // index into SpotSpec::wavelengthsNm
    int raysTotal = 0;
    bool hasRms = false;
    double centroidX = 0.0;
    double centroidY = 0.0;
    double rmsMm = 0.0;  // all wavelengths together, about the centroid

    int raysPassed() const { return static_cast<int>(xs.size()); }
};

std::vector<SpotField> computeSpot(const OpticalSystem& lens, const SpotSpec& spec = {});

}  // namespace gl::design
