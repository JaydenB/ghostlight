#include "gl/design/ghost_solver.h"

#include "gl/design/lens_metrics.h"

#include "optical_system.h"
#include "trace.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>

namespace gl::design {

namespace {

// SPEC section 6 and the mockup's solver (spec/mockups/V2Flare.dc.html).
constexpr double kBendScale = 4.0;   // 1/m per unit of the scaled variable
constexpr double kBendLimit = 8.0;   // 1/m either way
constexpr double kGapScale = 1.5;    // mm per unit
constexpr double kGapGrow = 6.0;     // mm
constexpr double kGapShrink = 1.5;   // mm
constexpr double kClearance = 0.08;  // mm

constexpr double kWPosition = 7.0;
constexpr double kWSize = 2.4;
constexpr double kWClearance = 12.0;
constexpr double kWPinPosition = 18.0;
constexpr double kWPinSize = 6.0;
constexpr double kWFocal = 30.0;
constexpr double kWSharp = 0.12;
constexpr double kWDistance = 0.05;

constexpr int kStepsPerUpdate = 5;
constexpr double kLambdaStart = 0.03;
constexpr double kFdStep = 0.01;
constexpr double kStepCap = 0.5;
constexpr double kMissPosition = 0.12;
constexpr double kMissSize = 0.22;
constexpr double kMinLightMm = 1.0;  // the light must be off centre to define "toward it"
constexpr int kBiasGrid = 16;        // pins; the dragged ghost uses the viewer's grid
constexpr double kBadResidual = 1e3;

double clampd(double v, double lo, double hi) {
    return std::min(std::max(v, lo), hi);
}

// Solves (A) x = b in place for a small dense symmetric positive system.
bool solveLinear(std::vector<double> a, std::vector<double> b, int n, std::vector<double>& x) {
    for (int c = 0; c < n; ++c) {
        int pivot = c;
        for (int r = c + 1; r < n; ++r)
            if (std::abs(a[r * n + c]) > std::abs(a[pivot * n + c])) pivot = r;
        if (!(std::abs(a[pivot * n + c]) > 1e-14)) return false;
        if (pivot != c) {
            for (int k = 0; k < n; ++k) std::swap(a[c * n + k], a[pivot * n + k]);
            std::swap(b[c], b[pivot]);
        }
        for (int r = c + 1; r < n; ++r) {
            const double f = a[r * n + c] / a[c * n + c];
            for (int k = c; k < n; ++k) a[r * n + k] -= f * a[c * n + k];
            b[r] -= f * b[c];
        }
    }
    x.assign(n, 0.0);
    for (int r = n - 1; r >= 0; --r) {
        double s = b[r];
        for (int k = r + 1; k < n; ++k) s -= a[r * n + k] * x[k];
        x[r] = s / a[r * n + r];
    }
    for (double v : x)
        if (!std::isfinite(v)) return false;
    return true;
}

double sumSquares(const std::vector<double>& r) {
    double s = 0;
    for (double v : r) s += v * v;
    return s;
}

}  // namespace

struct GhostSolver::Impl {
    struct Variable {
        enum Kind { Bend, Gap } kind;
        int element;      // index into elements
        int lastSurface;  // Gap: the surface whose thickness is the gap
        double lo, hi;    // bounds on the scaled variable
        double gap0;      // Gap: the starting gap, mm
    };
    struct Tracked {
        int a, b;
        double fraction0, logSize0;  // at drag start (pins hold these)
        double biasFraction = 0, biasLogSize = 0;
        // The cheap model's five rays: the centre of the pupil patch this
        // ghost's light gets through, and one spread either way in u and v.
        std::array<float, 5> u{}, v{};
    };

    LensPtr lens;
    std::shared_ptr<const OpticalSystem> base;
    OpticalSystem work;  // base with the current candidate applied
    std::vector<Variable> vars;
    GhostProbe probe;
    std::optional<GhostProbe> sharpCentre;
    std::optional<GhostProbe> sharpSide;
    Tracked dragged{};
    std::vector<Tracked> pins;
    bool keepFocal = true;
    bool keepSharp = true;
    FocalLengths focal0;
    float primaryNm = 587.56f;
    double blurCentre0 = 0, blurSide0 = 0;
    GhostMeasure startMeasure;
    // The dragged ghost's bundle measure at `x`, from the last refreshBias.
    GhostMeasure current;
    bool biasFresh = false;  // the biases were measured at `x`

    std::vector<double> x;
    double lambda = kLambdaStart;
    double targetFraction = 0, targetLogSize = 0;

    // Puts candidate `v` into `work`: same curvature change on every face of
    // a lens, and gaps that move everything in front (the sensor stays).
    void apply(const std::vector<double>& v) {
        work.surfaces = base->surfaces;
        const auto& els = *lens->elements;
        for (size_t i = 0; i < vars.size(); ++i) {
            const Variable& var = vars[i];
            if (var.kind == Variable::Bend) {
                const double dc = v[i] * kBendScale / 1000.0;
                const auto& e = els[var.element];
                for (size_t k = 0; k < e.surfaceIds.size(); ++k) {
                    Surface& s = work.surfaces[e.firstSurface + k];
                    const double c = (s.radius == 0.0f ? 0.0 : 1.0 / s.radius) + dc;
                    s.radius = c == 0.0 ? 0.0f : static_cast<float>(1.0 / c);
                }
            } else {
                const float delta = static_cast<float>(v[i] * kGapScale);
                work.surfaces[var.lastSurface].thickness += delta;
                for (int k = 0; k <= var.lastSurface; ++k) work.surfaces[k].z -= delta;
            }
        }
    }

    bool lightLanding(double& lx, double& ly) const {
        const TraceResult r = trace_primary_ray(
            launchRay(work, probe.angleX, probe.angleY, probe.u[0], probe.v[0]), work);
        if (r.status != TraceStatus::OK || !std::isfinite(r.position.x)) return false;
        lx = r.position.x;
        ly = r.position.y;
        return std::hypot(lx, ly) > 1e-6;
    }

    // The cheap model: the ghost's five patch rays. `work` must hold the candidate.
    bool modelMeasure(const Tracked& t, double lx, double ly, double& f, double& s) const {
        double px[5], py[5];
        bool ok[5];
        for (int k = 0; k < 5; ++k) {
            const TraceResult r = trace_ghost_ray(
                launchRay(work, probe.angleX, probe.angleY, t.u[k], t.v[k]), work, t.a, t.b);
            ok[k] = r.status == TraceStatus::OK && std::isfinite(r.position.x) &&
                    std::isfinite(r.position.y);
            px[k] = r.position.x;
            py[k] = r.position.y;
        }
        if (!ok[0]) return false;
        auto spread = [&](int i, int j) {
            if (ok[i] && ok[j]) return 0.5 * std::hypot(px[i] - px[j], py[i] - py[j]);
            if (ok[i]) return std::hypot(px[i] - px[0], py[i] - py[0]);
            if (ok[j]) return std::hypot(px[j] - px[0], py[j] - py[0]);
            return -1.0;
        };
        double hx = spread(1, 2);
        double hy = spread(3, 4);
        if (hx < 0 && hy < 0) return false;
        if (hx < 0) hx = hy;
        if (hy < 0) hy = hx;
        GhostFootprint g;
        g.cx = static_cast<float>(px[0]);
        g.cy = static_cast<float>(py[0]);
        f = fractionOfLight(g, static_cast<float>(lx), static_cast<float>(ly));
        s = std::log(std::sqrt(std::max(hx, 1e-3) * std::max(hy, 1e-3)));
        return std::isfinite(f) && std::isfinite(s);
    }

    // Where the ghost really is (bundle measure). `work` must hold the candidate.
    // Also re-centres the ghost's model rays on the patch its light uses now.
    bool trueMeasure(Tracked& t, double lx, double ly, GhostMeasure& m, int grid) const {
        m.footprint = measureGhostBundle(work, probe.angleX, probe.angleY, t.a, t.b, grid);
        if (!m.footprint.valid) return false;
        const float u0 = m.footprint.patchU, v0 = m.footprint.patchV;
        const float su = std::max(m.footprint.patchSu, 0.005f);
        const float sv = std::max(m.footprint.patchSv, 0.005f);
        t.u = {u0, u0 + su, u0 - su, u0, u0};
        t.v = {v0, v0, v0, v0 + sv, v0 - sv};
        m.fraction = fractionOfLight(m.footprint, static_cast<float>(lx), static_cast<float>(ly));
        m.logSize = std::log(std::sqrt(static_cast<double>(m.footprint.halfX) * m.footprint.halfY));
        m.ok = std::isfinite(m.fraction) && std::isfinite(m.logSize);
        return m.ok;
    }

    // All residual terms for candidate v. False if the candidate is unusable
    // (crossed surfaces, a ghost or the light lost).
    bool residuals(const std::vector<double>& v, std::vector<double>& r, double* fOut = nullptr,
                   double* sOut = nullptr) {
        apply(v);
        r.clear();
        const double clear = minClearance(work);
        double lx = 0, ly = 0;
        double f = 0, s = 0;
        const bool ok = clear >= 0.0 && lightLanding(lx, ly) && modelMeasure(dragged, lx, ly, f, s);
        if (!ok) return false;
        f += dragged.biasFraction;
        s += dragged.biasLogSize;
        if (fOut) *fOut = f;
        if (sOut) *sOut = s;
        r.push_back((f - targetFraction) * kWPosition);
        r.push_back((s - targetLogSize) * kWSize);
        r.push_back(std::min(0.0, clear - kClearance) * kWClearance);
        for (const auto& p : pins) {
            double pf = 0, ps = 0;
            if (modelMeasure(p, lx, ly, pf, ps)) {
                r.push_back((pf + p.biasFraction - p.fraction0) * kWPinPosition);
                r.push_back((ps + p.biasLogSize - p.logSize0) * kWPinSize);
            } else {
                r.push_back(kBadResidual);
                r.push_back(kBadResidual);
            }
        }
        if (keepFocal) {
            const FocalLengths fl = paraxialFocalLength(work, primaryNm);
            if (!fl.ok) return false;
            r.push_back((fl.x / focal0.x - 1.0) * kWFocal);
            r.push_back((fl.y / focal0.y - 1.0) * kWFocal);
        }
        if (keepSharp && sharpCentre && sharpSide) {
            r.push_back((probeBlur(work, *sharpCentre, true) / blurCentre0 - 1.0) * kWSharp);
            r.push_back((probeBlur(work, *sharpSide, false) / blurSide0 - 1.0) * kWSharp);
        }
        for (double xi : v) r.push_back(xi * kWDistance);
        for (double ri : r)
            if (!std::isfinite(ri)) return false;
        return true;
    }

    // Measures the real ghost (and pins) at the current point, so the cheap
    // model's offsets from the render are corrected for this update.
    void refreshBias() {
        biasFresh = true;
        current = {};
        apply(x);
        if (auto p = reaimProbe(work, probe)) probe = *p;
        double lx = 0, ly = 0;
        if (!lightLanding(lx, ly)) return;
        auto correct = [&](Tracked& t, int grid, GhostMeasure* keep) {
            double mf = 0, ms = 0;
            GhostMeasure m;
            if (trueMeasure(t, lx, ly, m, grid) && modelMeasure(t, lx, ly, mf, ms)) {
                t.biasFraction = m.fraction - mf;
                t.biasLogSize = m.logSize - ms;
                if (keep) *keep = m;
            }
        };
        correct(dragged, kGhostBundleGrid, &current);
        for (auto& p : pins) correct(p, kBiasGrid, nullptr);
    }

    LensDelta delta() const {
        LensDelta d;
        const auto& els = *lens->elements;
        for (size_t i = 0; i < vars.size(); ++i) {
            const Variable& var = vars[i];
            if (var.kind == Variable::Bend) {
                if (x[i] != 0.0)
                    d.push_back({LensEdit::Kind::Bend, els[var.element].id, x[i] * kBendScale});
            } else if (x[i] != 0.0) {
                d.push_back({LensEdit::Kind::Gap, base->surface_ids[var.lastSurface],
                             var.gap0 + x[i] * kGapScale});
            }
        }
        return d;
    }
};

GhostSolver::GhostSolver(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
GhostSolver::~GhostSolver() = default;
GhostSolver::GhostSolver(GhostSolver&&) noexcept = default;
GhostSolver& GhostSolver::operator=(GhostSolver&&) noexcept = default;

std::optional<GhostSolver> GhostSolver::start(const SolverInputs& in, std::string* why) {
    auto fail = [&](const char* message) -> std::optional<GhostSolver> {
        if (why) *why = message;
        return std::nullopt;
    };
    if (!in.lens || !in.lens->system || !in.lens->elements) return fail("No lens.");
    auto m = std::make_unique<Impl>();
    m->lens = in.lens;
    m->base = in.lens->system;
    m->work = *m->base;
    m->keepFocal = in.keepFocalLength;
    m->keepSharp = in.keepSharp;

    const auto resolve = [&](const GhostId& g, Impl::Tracked& t) {
        t.a = in.lens->surfaceIndex(g.surfA);
        t.b = in.lens->surfaceIndex(g.surfB);
        return t.a >= 0 && t.b > t.a;
    };
    if (!resolve(in.dragged, m->dragged)) return fail("That ghost isn't in this lens.");

    auto probe = aimProbe(*m->base, in.calibration, in.light);
    if (!probe) return fail("No light gets through the lens from there.");
    m->probe = *probe;
    double lx = 0, ly = 0;
    if (!m->lightLanding(lx, ly) || std::hypot(lx, ly) < kMinLightMm)
        return fail("Move the light away from the centre to drag a ghost.");

    if (!m->trueMeasure(m->dragged, lx, ly, m->startMeasure, kGhostBundleGrid))
        return fail("That ghost can't be measured from here.");
    m->dragged.fraction0 = m->startMeasure.fraction;
    m->dragged.logSize0 = m->startMeasure.logSize;

    for (const auto& pin : in.pins) {
        Impl::Tracked t{};
        GhostMeasure pm;
        if (pin == in.dragged || !resolve(pin, t) || !m->trueMeasure(t, lx, ly, pm, kBiasGrid))
            continue;
        t.fraction0 = pm.fraction;
        t.logSize0 = pm.logSize;
        m->pins.push_back(t);
    }

    m->primaryNm = in.primaryNm;
    m->focal0 = paraxialFocalLength(*m->base, m->primaryNm);
    if (m->keepFocal && !m->focal0.ok) m->keepFocal = false;
    if (m->keepSharp) {
        m->sharpCentre = aimProbeAtAngle(*m->base, 0.0f, 0.0f);
        m->sharpSide = aimProbeAtAngle(*m->base, 0.0f, 10.0f * 3.14159265f / 180.0f);
        if (m->sharpCentre && m->sharpSide) {
            m->blurCentre0 = std::max(probeBlur(*m->base, *m->sharpCentre, true), 1e-4);
            m->blurSide0 = std::max(probeBlur(*m->base, *m->sharpSide, false), 1e-4);
        } else {
            m->keepSharp = false;
        }
    }

    // Unknowns: a bend per unlocked lens, a gap after every unlocked element but the last.
    const auto& els = *in.lens->elements;
    for (int i = 0; i < static_cast<int>(els.size()); ++i) {
        const auto& e = els[i];
        if (in.lockedElements.count(e.id)) continue;
        if (e.hasGlass)
            m->vars.push_back({Impl::Variable::Bend, i, -1, -kBendLimit / kBendScale,
                               kBendLimit / kBendScale, 0.0});
        if (i + 1 < static_cast<int>(els.size())) {
            const int last = e.firstSurface + static_cast<int>(e.surfaceIds.size()) - 1;
            const double gap0 = m->base->surfaces[last].thickness;
            const double shrink = std::min(kGapShrink, std::max(0.0, gap0 - kClearance));
            m->vars.push_back(
                {Impl::Variable::Gap, i, last, -shrink / kGapScale, kGapGrow / kGapScale, gap0});
        }
    }
    if (m->vars.empty()) return fail("Every lens is locked.");
    m->x.assign(m->vars.size(), 0.0);
    return GhostSolver(std::move(m));
}

GhostSolver::Result GhostSolver::step(double targetFraction, double targetLogSize) {
    const auto t0 = std::chrono::steady_clock::now();
    Impl& m = *impl_;
    m.targetFraction = targetFraction;
    m.targetLogSize = targetLogSize;
    // The previous step measured where it ended, which is where this starts.
    if (!m.biasFresh) m.refreshBias();

    Result res;
    const int n = static_cast<int>(m.vars.size());
    std::vector<double> r0;
    double f = 0, s = 0;
    if (!m.residuals(m.x, r0, &f, &s)) {
        // The current lens can't be measured (shouldn't happen); report as is.
        res.delta = m.delta();
        res.outOfReach = true;
        res.fraction = m.startMeasure.fraction;
        res.logSize = m.startMeasure.logSize;
        res.targetFraction = targetFraction;
        res.targetLogSize = targetLogSize;
        return res;
    }
    double cost = sumSquares(r0);

    std::vector<double> rj;
    std::vector<double> J;
    for (int it = 0; it < kStepsPerUpdate; ++it) {
        // Forward-difference Jacobian in scaled units, stepping inward from a bound.
        const int rows = static_cast<int>(r0.size());
        J.assign(static_cast<size_t>(rows) * n, 0.0);
        for (int j = 0; j < n; ++j) {
            std::vector<double> xj = m.x;
            const double h = m.x[j] > 0.0 ? -kFdStep : kFdStep;
            xj[j] += h;
            if (!m.residuals(xj, rj) || static_cast<int>(rj.size()) != rows)
                continue;  // column stays 0
            for (int i = 0; i < rows; ++i) J[static_cast<size_t>(i) * n + j] = (rj[i] - r0[i]) / h;
        }
        // (J'J + lambda I) dx = -J'r
        std::vector<double> A(static_cast<size_t>(n) * n, 0.0);
        std::vector<double> g(n, 0.0);
        for (int i = 0; i < rows; ++i)
            for (int a = 0; a < n; ++a) {
                const double ja = J[static_cast<size_t>(i) * n + a];
                if (ja == 0.0) continue;
                g[a] -= ja * r0[i];
                for (int b = 0; b < n; ++b)
                    A[static_cast<size_t>(a) * n + b] += ja * J[static_cast<size_t>(i) * n + b];
            }
        for (int a = 0; a < n; ++a) A[static_cast<size_t>(a) * n + a] += m.lambda;
        std::vector<double> dx;
        if (!solveLinear(A, g, n, dx)) {
            m.lambda *= 6.0;
            continue;
        }
        std::vector<double> xn = m.x;
        for (int j = 0; j < n; ++j)
            xn[j] = clampd(m.x[j] + clampd(dx[j], -kStepCap, kStepCap), m.vars[j].lo, m.vars[j].hi);
        std::vector<double> rn;
        double fn = 0, sn = 0;
        // A step that crosses surfaces or loses the ghost is rejected outright.
        if (m.residuals(xn, rn, &fn, &sn) && sumSquares(rn) < cost) {
            m.x = std::move(xn);
            r0 = std::move(rn);
            cost = sumSquares(r0);
            f = fn;
            s = sn;
            m.lambda *= 0.5;
            m.biasFresh = false;
            ++res.acceptedSteps;
        } else {
            m.lambda *= 6.0;
        }
    }

    // Measure where it ended, as the viewer will: that is what the result
    // reports and what the next step's model is corrected by.
    if (!m.biasFresh) m.refreshBias();
    if (m.current.ok) {
        f = m.current.fraction;
        s = m.current.logSize;
        res.footprint = m.current.footprint;
    }
    res.delta = m.delta();
    res.fraction = f;
    res.logSize = s;
    res.targetFraction = targetFraction;
    res.targetLogSize = targetLogSize;
    res.cost = cost;
    res.outOfReach =
        std::abs(f - targetFraction) > kMissPosition || std::abs(s - targetLogSize) > kMissSize;
    res.ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

const GhostMeasure& GhostSolver::startMeasure() const {
    return impl_->startMeasure;
}

int GhostSolver::variableCount() const {
    return static_cast<int>(impl_->vars.size());
}

}  // namespace gl::design
