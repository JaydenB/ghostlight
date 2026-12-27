#pragma once

#include "gl/design/flare_context.h"
#include "gl/design/lens_edit.h"
#include "gl/design/lens_snapshot.h"
#include "gl/design/lens_structure.h"
#include "gl/design/session.h"

#include <any>
#include <functional>
#include <memory>
#include <string>

namespace gl {

class CommandRegistry;
class AppServices;

// Everything a panel's job may read. All of it is immutable or a copy.
struct JobInputs {
    LensPtr lens;
    design::Session session;
    std::shared_ptr<const design::FlareContext> flare;  // null until the first render
};

// Work a panel hands to a worker thread. It must own copies of everything it
// reads: never `this`, a pointer or a reference to panel state.
using Job = std::function<std::any()>;

// What a panel's last job was sent for. The app asks for a job on any session
// change (the light, the gain, the selection), and most panels read only part
// of it: job() returns an empty Job when `changed` says nothing it reads did,
// and the panel keeps its last result. UI thread only, like job() itself.
template <class Key>
class JobGate {
public:
    bool changed(const Key& key) const {
        if (have_ && key == last_) return false;
        last_ = key;
        have_ = true;
        return true;
    }
    void reset() { have_ = false; }

private:
    mutable Key last_{};
    mutable bool have_ = false;
};

// What the app gives a panel while it draws. UI thread only.
class PanelContext {
public:
    virtual ~PanelContext() = default;

    // The lens now, or null when none is open.
    virtual LensPtr lens() const = 0;
    virtual design::Session& session() = 0;
    virtual CommandRegistry& commands() = 0;
    virtual AppServices& services() = 0;

    // One undo step. False if the edit was refused.
    virtual bool edit(const std::string& label, const design::LensDelta& delta) = 0;
    // A change to the lens's make-up, one undo step. If refused, the reason
    // is shown to the user and this returns false.
    virtual bool edit(const std::string& label, const design::StructuralEdit& edit) = 0;
    // Any other change to the .lens JSON, one undo step. `change` returns
    // false to make no change.
    virtual bool editJson(const std::string& label,
                          const std::function<bool(design::Json&)>& change) = 0;
    // A drag is one undo step. Each update replaces the previous one.
    virtual void beginGesture(const std::string& label) = 0;
    virtual bool updateGesture(const design::LensDelta& delta) = 0;
    virtual void endGesture(bool commit) = 0;

    // Ask for the panel's job to run again, e.g. after a setting changed.
    virtual void recompute() = 0;

    // Names a screen rectangle this frame (e.g. "light"), so --script can aim
    // mouse input at it. Pixels.
    virtual void markRegion(const char* name, float x, float y, float w, float h) = 0;

    // The last finished result, or null if none yet or of another type.
    template <class T>
    const T* resultAs() const {
        return std::any_cast<T>(&result());
    }

protected:
    virtual const std::any& result() const = 0;
};

// One dockable panel. Each lives in its own folder under panels/.
struct Panel {
    virtual ~Panel() = default;

    // Window title, also the panel's identity in saved layouts.
    virtual const char* title() const = 0;

    // UI thread, when the lens, the session, the flare context or a setting
    // changes. Copy what the job needs. The returned function runs on a worker
    // thread. Empty = nothing to compute.
    virtual Job job(const JobInputs& in) const {
        (void)in;
        return {};
    }

    // UI thread, every frame. Draw only; never calculate here.
    virtual void draw(PanelContext& cx) = 0;
};

}  // namespace gl
