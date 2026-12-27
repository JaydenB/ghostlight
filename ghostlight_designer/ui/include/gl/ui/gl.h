#pragma once

// OpenGL functions for our own drawing (ImGui's backend has its own loader).
// Include this instead of any other GL header.
#include <glad/gl.h>

namespace gl::ui {

// Loads GL function pointers for the current context. Call once after
// making a context current. False if the driver lacks OpenGL 3.3.
bool loadGl();

}  // namespace gl::ui
