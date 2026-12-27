#include "ghost_drag.h"

#include <algorithm>
#include <cmath>

namespace gl {

namespace {
// Target limits, from the mockup.
constexpr double kMinFraction = -1.6;
constexpr double kMaxFraction = 1.6;
constexpr double kMinRadiusMm = 0.4;
constexpr double kMaxRadiusMm = 24.0;
}  // namespace

// Everything one drag needs. Built on the UI thread, then only touched by the
// solver thread (each task gets the same shared_ptr, and tasks run one at a time).
struct GhostDragService::Shared {
    std::uint64_t dragId = 0;
    design::SolverInputs inputs;
    GhostDragMode mode = GhostDragMode::Move;
    float pointerStartX = 0.0f;
    float pointerStartY = 0.0f;
    bool started = false;  // solver construction attempted
    std::optional<design::GhostSolver> solver;
    std::string why;
    double lightX = 0.0;  // light's landing at drag start, mm
    double lightY = 0.0;
};

struct GhostDragService::Update {
    std::uint64_t dragId = 0;
    bool ok = false;
    std::string why;
    design::GhostSolver::Result result;
};

GhostDragService::GhostDragService(std::function<void()> wake)
    : results_(std::make_shared<design::ResultSlot<std::shared_ptr<Update>>>()),
      worker_("solver", std::move(wake)) {}

GhostDragService::~GhostDragService() = default;

void GhostDragService::begin(const LensPtr& lens, std::shared_ptr<const design::FlareContext> flare,
                             const design::Session& session, const design::GhostId& ghost,
                             GhostDragMode mode, float pointerX, float pointerY) {
    state_ = GhostDragState{};
    if (!lens || !flare) {
        state_.message = "Wait for the first picture before dragging a ghost.";
        return;
    }
    auto sh = std::make_shared<Shared>();
    sh->dragId = ++dragId_;
    sh->inputs.lens = lens;
    sh->inputs.calibration = flare->calibration;
    sh->inputs.light = {session.lightX, session.lightY, session.formatWidthMm() * 0.5f,
                        session.formatHeightMm() * 0.5f};
    sh->inputs.dragged = ghost;
    sh->inputs.pins = session.pins;
    sh->inputs.lockedElements = session.lockedElements;
    sh->inputs.keepFocalLength = session.keepFocalLength;
    sh->inputs.keepSharp = session.keepSharp;
    sh->inputs.primaryNm = session.system.analysis.primaryNm();
    sh->mode = mode;
    sh->pointerStartX = pointerX;
    sh->pointerStartY = pointerY;
    shared_ = std::move(sh);
    pointerX_ = pointerX;
    pointerY_ = pointerY;
    state_.active = true;
    submit();
}

void GhostDragService::move(float pointerX, float pointerY) {
    if (!state_.active || (pointerX == pointerX_ && pointerY == pointerY_)) return;
    pointerX_ = pointerX;
    pointerY_ = pointerY;
    submit();
}

void GhostDragService::end() {
    state_.active = false;
    ++dragId_;  // results still in flight belong to the old drag and are dropped
    shared_.reset();
}

void GhostDragService::submit() {
    const float px = pointerX_;
    const float py = pointerY_;
    const std::uint64_t serial = ++serial_;
    worker_.submit([sh = shared_, px, py, serial, out = results_] {
        auto u = std::make_shared<Update>();
        u->dragId = sh->dragId;
        if (!sh->started) {
            sh->started = true;
            sh->solver = design::GhostSolver::start(sh->inputs, &sh->why);
            if (sh->solver) {
                // The light's landing, for turning pointer motion into a fraction.
                if (auto p = design::aimProbe(*sh->inputs.lens->system, sh->inputs.calibration,
                                              sh->inputs.light)) {
                    sh->lightX = p->lightX;
                    sh->lightY = p->lightY;
                }
            }
        }
        if (!sh->solver) {
            u->why = sh->why;
            out->put(serial, std::move(u));
            return;
        }
        const auto& s0 = sh->solver->startMeasure();
        double targetF = s0.fraction;
        double targetS = s0.logSize;
        if (sh->mode == GhostDragMode::Move) {
            // Only motion along the line from the centre to the light counts.
            const double l2 = sh->lightX * sh->lightX + sh->lightY * sh->lightY;
            const double dx = px - sh->pointerStartX;
            const double dy = py - sh->pointerStartY;
            if (l2 > 1e-9) targetF = s0.fraction + (dx * sh->lightX + dy * sh->lightY) / l2;
            targetF = std::clamp(targetF, kMinFraction, kMaxFraction);
        } else {
            // The size handle sits on the ghost's right edge: radius = distance
            // from the ghost's centre, keeping its X:Y shape.
            const auto& fp = s0.footprint;
            const double r = std::clamp(static_cast<double>(std::hypot(px - fp.cx, py - fp.cy)),
                                        kMinRadiusMm, kMaxRadiusMm);
            targetS = std::log(r) + (s0.logSize - std::log(std::max(fp.halfX, 0.01f)));
        }
        u->result = sh->solver->step(targetF, targetS);
        u->ok = true;
        out->put(serial, std::move(u));
    });
}

std::optional<design::LensDelta> GhostDragService::poll() {
    auto r = results_->take();
    if (!r || !state_.active || r->value->dragId != dragId_) return std::nullopt;
    const Update& u = *r->value;
    if (!u.ok) {
        state_.message = u.why;
        return std::nullopt;
    }
    state_.message.clear();
    state_.outOfReach = u.result.outOfReach;
    state_.solveMs = u.result.ms;
    solveTimes_.push_back(u.result.ms);
    state_.fraction = u.result.fraction;
    state_.logSize = u.result.logSize;
    state_.targetFraction = u.result.targetFraction;
    state_.targetLogSize = u.result.targetLogSize;
    state_.footprint = u.result.footprint;
    ++state_.updates;
    return u.result.delta;
}

}  // namespace gl
