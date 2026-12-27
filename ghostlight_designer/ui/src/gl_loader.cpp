#define GLAD_GL_IMPLEMENTATION
#include "gl/ui/gl.h"

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

namespace gl::ui {

bool loadGl() {
    return gladLoadGL(reinterpret_cast<GLADloadfunc>(glfwGetProcAddress)) != 0;
}

}  // namespace gl::ui
