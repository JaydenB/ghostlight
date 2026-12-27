# No ImGui here. Builds and tests with or without the CUDA toolkit.
add_library(gl_design STATIC
    src/core_info.cpp
)
add_library(gl::design ALIAS gl_design)
target_include_directories(gl_design PUBLIC include)
target_link_libraries(gl_design PUBLIC gl::core)
gl_target_defaults(gl_design)
