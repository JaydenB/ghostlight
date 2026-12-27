add_executable(design_tests
    test_main.cpp
    design/test_core_link.cpp
    design/test_flare_quality.cpp
    design/test_ghost_geometry.cpp
    design/test_ghost_solver.cpp
    design/test_lens_cost.cpp
    design/test_lens_document.cpp
    design/test_lens_metrics.cpp
    design/test_math_expr.cpp
    design/test_spot.cpp
    design/test_workers.cpp
)
target_link_libraries(design_tests PRIVATE gl::design doctest::doctest)
target_compile_definitions(design_tests PRIVATE
    GL_LENSES_DIR="${GL_REPO_ROOT}/lenses"
    GL_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/golden"
)
gl_target_defaults(design_tests)
add_test(NAME design_tests COMMAND design_tests)

# Tests that need ImGui, OpenGL or OCIO.
if(GL_BUILD_APP)
    add_executable(ui_tests
        test_main.cpp
        ui/test_ocio_display.cpp
    )
    target_link_libraries(ui_tests PRIVATE gl::ui doctest::doctest)
    gl_target_defaults(ui_tests)
    add_test(NAME ui_tests COMMAND ui_tests)
endif()

# Tests that need an NVIDIA GPU. Built only with CUDA; run on the owner's machine.
if(GL_WITH_CUDA)
    add_executable(gpu_tests
        test_main.cpp
        gpu/test_ghost_match.cpp
    )
    target_link_libraries(gpu_tests PRIVATE gl::design doctest::doctest)
    target_compile_definitions(gpu_tests PRIVATE GL_LENSES_DIR="${GL_REPO_ROOT}/lenses")
    gl_target_defaults(gpu_tests)
    if(WIN32 AND GL_CUDA_BIN_DIR)
        file(GLOB _gl_cuda_dlls_t "${GL_CUDA_BIN_DIR}/cudart64_*.dll" "${GL_CUDA_BIN_DIR}/cufft64_*.dll"
                                  "${GL_CUDA_BIN_DIR}/x64/cudart64_*.dll" "${GL_CUDA_BIN_DIR}/x64/cufft64_*.dll")
        add_custom_command(TARGET gpu_tests POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different ${_gl_cuda_dlls_t} $<TARGET_FILE_DIR:gpu_tests>)
    endif()
    add_test(NAME gpu_tests COMMAND gpu_tests)
endif()
