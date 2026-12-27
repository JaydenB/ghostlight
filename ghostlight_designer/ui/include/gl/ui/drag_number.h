#pragma once

#include <cfloat>

namespace gl::ui {

// What happened to a number field this frame.
struct DragNumberEvent {
    bool started = false;  // a drag began: begin a gesture
    bool changed = false;  // `value` is new
    bool ended = false;    // the drag ended: end the gesture
    bool typed = false;    // the value was typed (one edit, not a gesture)
    double value = 0.0;
};

// A number you drag to change. Ctrl-click or double-click to type it,
// including a calculation such as 25/2; bad input puts the old value back.
// Fills the cell's width unless given a width in pixels.
DragNumberEvent dragNumber(const char* id, double value, float speed, double min, double max,
                           const char* format, float width = -FLT_MIN);

}  // namespace gl::ui
