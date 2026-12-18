// nuke_bridge.cpp — see nuke_bridge.h.
#include "nuke_bridge.h"

#include <cmath>
#include <cstdio>
#include <set>
#include <sstream>

namespace {

constexpr double kDLine = 587.5618;   // nm, blob.py's optics.D_LINE
constexpr double kPi    = 3.14159265358979323846;

// The medium after surface k at the d line, in double (blob.py's optics.glass_index).
double index_d(const Surface& s)
{
    if (s.disp_model == DISP_SELLMEIER)
    {
        const double um2 = (kDLine / 1000.0) * (kDLine / 1000.0);
        double n2 = 1.0;
        for (int i = 0; i < 3; ++i)
            if (s.sellmeier_B[i] != 0.0f)
                n2 += double(s.sellmeier_B[i]) * um2 / (um2 - double(s.sellmeier_C[i]));
        return std::sqrt(n2 > 1e-6 ? n2 : 1e-6);
    }
    if (s.disp_model == DISP_ABBE)
        return s.ior;
    return 1.0;
}

// The element roll, in degrees: R = Ry(tilt_y) Rx(tilt_x) Rz(roll) row-major, so
// R[3] = cos(tilt_x) sin(roll) and R[4] = cos(tilt_x) cos(roll).
double roll_deg(const Surface& s)
{
    return std::atan2(double(s.rot[3]), double(s.rot[4])) * 180.0 / kPi;
}

bool tilted(const Surface& s)
{
    return std::fabs(s.rot[2]) > 1e-6f || std::fabs(s.rot[5]) > 1e-6f;
}

// A cylinder's radius in one meridian (blob.py's optics._meridian_radius): the axis
// the cylinder is straight along, turned by the roll, sets how much of its power
// each meridian sees.
double meridian_radius(const Surface& s, char meridian)
{
    const double R = s.radius;
    if (s.form != FORM_CYLINDRICAL || R == 0.0)
        return R;
    const double a = roll_deg(s) * kPi / 180.0 + (s.cyl_axis == CYL_AXIS_Y ? 0.0 : kPi / 2.0);
    const double w = (meridian == 'x') ? std::cos(a) * std::cos(a) : std::sin(a) * std::sin(a);
    return w < 1e-12 ? 0.0 : R / w;
}

int stop_index(const OpticalSystem& lens)
{
    for (int k = 0; k < lens.num_surfaces(); ++k)
        if (lens.surfaces[k].is_stop)
            return k;
    return -1;
}

// %r-like: enough digits to read back the same double.
std::string num(double v)
{
    char b[40];
    std::snprintf(b, sizeof b, "%.17g", v);
    return b;
}

bool fail(std::string* err, const std::string& msg)
{
    if (err) *err = msg;
    return false;
}

} // namespace

bool nuke_paraxial(const OpticalSystem& lens, char meridian, double& efl, double& bfd, double& ep_radius)
{
    const int N = lens.num_surfaces(), stop = stop_index(lens);
    if (N < 2 || stop < 0)
        return false;
    double A = 1.0, B = 0.0, C = 0.0, D = 1.0, n = 1.0, y = 1.0, u = 0.0, h_stop = 0.0;
    for (int k = 0; k < N; ++k)
    {
        const Surface& s = lens.surfaces[k];
        const double n2 = index_d(s), R = meridian_radius(s, meridian);
        const double P = R != 0.0 ? (n2 - n) / R : 0.0;
        C -= P * A;
        D -= P * B;
        u = (n * u - y * P) / n2;
        if (k == stop)
            h_stop = y;
        if (k < N - 1)
        {
            const double th = double(lens.surfaces[k + 1].z) - double(s.z);
            const double t = th / n2;
            A += t * C;
            B += t * D;
            y += th * u;
        }
        n = n2;
    }
    efl = -1.0 / C;
    bfd = -A / C;
    ep_radius = h_stop != 0.0 ? lens.surfaces[stop].semi_aperture / std::fabs(h_stop) : NAN;
    return true;
}

bool nuke_lens_text(const OpticalSystem& lens, std::string& out, std::string* err, float nominal_fno,
                    const std::vector<NukeGhostPath>* paths, const std::string& display_name)
{
    const int N = lens.num_surfaces(), stop = stop_index(lens);
    if (N < 2)
        return fail(err, "the lens has fewer than two surfaces");
    if (stop < 0)
        return fail(err, "the lens has no aperture stop");
    for (int k = 0; k < N; ++k)
        if (!lens.surfaces[k].is_active)
            return fail(err, "surface " + std::to_string(k) + " is muted; the Nuke node has no muted surfaces");

    double efl, bfd, ep;
    nuke_paraxial(lens, 'y', efl, bfd, ep);
    const double sa_stop = lens.surfaces[stop].semi_aperture;
    const double mEP = (ep == ep && sa_stop > 0.0) ? ep / sa_stop : 1.0;
    const double fno = nominal_fno > 0.0f ? double(nominal_fno) : efl / (2.0 * ep);

    std::string name = display_name.empty() ? lens.name : display_name;
    for (char& c : name)
        if (c == '\n' || c == '\r') c = ' ';
    if (name.empty()) name = "lens";

    std::ostringstream o;
    o << "GHOSTLIGHT_LENS 1\n";
    o << "name " << name << "\n";
    o << "lens " << N << " " << stop << " " << num(fno) << " " << num(efl) << " " << num(mEP) << "\n";

    std::set<std::string> notes;
    for (int k = 0; k < N; ++k)
    {
        const Surface& s = lens.surfaces[k];
        int form = 0;
        if (s.form == FORM_CYLINDRICAL && s.radius != 0.0f)
            form = (s.cyl_axis == CYL_AXIS_Y) ? 2 : 3;   // 2: curved in x-z, 3: curved in y-z
        else if (s.form == FORM_ASPHERE)
            form = 1;

        int coat = 0, layers = 0;
        double tint[3] = {0.0, 0.0, 0.0}, strength = 0.0;
        const Coating& c = s.coating;
        const bool has_stack = k < int(lens.coating_tables.size()) && !lens.coating_tables[k].layers.empty();
        if (has_stack)
        {   // a thin-film stack: the simple model with the same layer count (as blob.py)
            coat = 1;
            layers = int(lens.coating_tables[k].layers.size());
            notes.insert("thin-film 'layers' coating traced as the simple model");
        }
        else if (c.model == CoatingModel::SIMPLE)
        {
            if (c.ar_layers > 0) { coat = 1; layers = c.ar_layers; }
        }
        else if (c.model == CoatingModel::ARTIST)
        {
            coat = 2;
            tint[0] = c.tint_r; tint[1] = c.tint_g; tint[2] = c.tint_b;
            strength = c.tint_strength;
        }
        else
            notes.insert("spectral / angular / Gaussian table coating traced as bare glass");

        int glass = 0;
        double g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (s.disp_model == DISP_SELLMEIER)
        {
            glass = 2;
            for (int i = 0; i < 3; ++i) { g[i] = s.sellmeier_B[i]; g[4 + i] = s.sellmeier_C[i]; }
        }
        else if (s.disp_model == DISP_ABBE)
        {
            glass = 1;
            g[0] = s.ior; g[1] = s.abbe_v;
        }

        if (tilted(s) || s.decenter_x != 0.0f || s.decenter_y != 0.0f)
            notes.insert("tilted or decentred elements traced centred and square to the axis");

        const double row[12] = {double(s.z), double(s.radius), form == 1 ? double(s.conic_k) : 0.0, double(form),
                                roll_deg(s), double(s.semi_aperture), double(coat), double(layers),
                                tint[0], tint[1], tint[2], strength};
        o << "s";
        for (double v : row) o << " " << num(v);
        o << " " << glass;
        for (double v : g) o << " " << num(v);
        for (int i = 0; i < 8; ++i)
            o << " " << num(form == 1 && i < s.n_asphere_terms && i < MAX_ASPHERE_TERMS ? double(s.asphere_terms[i]) : 0.0);
        o << "\n";
    }

    std::vector<NukeGhostPath> all;
    if (!paths)
    {
        for (int q = 0; q < N; ++q)
            for (int p = q + 1; p < N; ++p)
                if (q != stop && p != stop)
                    all.push_back({q, p, 0.0f});
        paths = &all;
    }
    std::ostringstream po;
    int n_paths = 0;
    for (const NukeGhostPath& pp : *paths)
    {
        if (pp.q < 0 || pp.p <= pp.q || pp.p >= N || pp.q == stop || pp.p == stop)
            return fail(err, "ghost path " + std::to_string(pp.q) + " -> " + std::to_string(pp.p) + " is not a pair of surfaces in front of and behind each other, apart from the stop");
        po << "p " << pp.q << " " << pp.p << " " << num(pp.share) << "\n";
        ++n_paths;
    }
    o << "pairs " << n_paths << "\n" << po.str();
    for (const std::string& n : notes)
        o << "note " << n << "\n";
    out = o.str();
    return true;
}
