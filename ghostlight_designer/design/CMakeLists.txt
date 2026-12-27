# No ImGui here. Builds and tests with or without the CUDA toolkit.
add_library(gl_design STATIC
    src/catalogues.cpp
    src/coating_model.cpp
    src/core_info.cpp
    src/flare_dump.cpp
    src/flare_quality.cpp
    src/flare_settings.cpp
    src/ghost_geometry.cpp
    src/ghost_solver.cpp
    src/job_pool.cpp
    src/lens_cost.cpp
    src/lens_document.cpp
    src/lens_edit.cpp
    src/lens_json.cpp
    src/lens_metrics.cpp
    src/lens_overrides.cpp
    src/lens_shape.cpp
    src/lens_snapshot.cpp
    src/lens_structure.cpp
    src/math_expr.cpp
    src/pose_bake.cpp
    src/source_sampling.cpp
    src/spot.cpp
    src/system_settings.cpp
    src/viewport_rays.cpp
)
add_library(gl::design ALIAS gl_design)
target_include_directories(gl_design PUBLIC include)
target_link_libraries(gl_design PUBLIC gl::core)
gl_target_defaults(gl_design)
