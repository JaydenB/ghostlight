# No ImGui here. Builds and tests with or without the CUDA toolkit.
add_library(gl_design STATIC
    src/core_info.cpp
    src/flare_quality.cpp
    src/ghost_geometry.cpp
    src/ghost_solver.cpp
    src/job_pool.cpp
    src/lens_cost.cpp
    src/lens_document.cpp
    src/lens_edit.cpp
    src/lens_metrics.cpp
    src/lens_snapshot.cpp
    src/math_expr.cpp
    src/spot.cpp
)
add_library(gl::design ALIAS gl_design)
target_include_directories(gl_design PUBLIC include)
target_link_libraries(gl_design PUBLIC gl::core)
gl_target_defaults(gl_design)
