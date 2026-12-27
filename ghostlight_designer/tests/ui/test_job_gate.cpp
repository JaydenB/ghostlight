// A panel's job runs again only when something it reads changed, so a light
// drag doesn't re-run every lens-only panel on each step.
#include <doctest/doctest.h>

#include "gl/ui/panel.h"

#include <cstdint>

TEST_CASE("JobGate passes the first key and each change, and holds repeats") {
    gl::JobGate<std::uint64_t> gate;
    CHECK(gate.changed(7));
    CHECK_FALSE(gate.changed(7));
    CHECK(gate.changed(8));
    CHECK_FALSE(gate.changed(8));
    CHECK(gate.changed(7));  // going back is a change too
}

TEST_CASE("JobGate::reset makes the next key pass") {
    gl::JobGate<int> gate;
    CHECK(gate.changed(1));
    gate.reset();
    CHECK(gate.changed(1));
}
