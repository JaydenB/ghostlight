add_executable(design_tests
    test_main.cpp
    design/test_catalogues.cpp
    design/test_coating_model.cpp
    design/test_core_link.cpp
    design/test_flare_quality.cpp
    design/test_ghost_geometry.cpp
    design/test_ghost_solver.cpp
    design/test_lens_cost.cpp
    design/test_lens_document.cpp
    design/test_lens_json.cpp
    design/test_lens_structure.cpp
    design/test_lens_metrics.cpp
    design/test_math_expr.cpp
    design/test_spot.cpp
    design/test_workers.cpp
)
target_link_libraries(design_tests PRIVATE gl::design doctest::doctest)
target_compile_definitions(design_tests PRIVATE
    GL_LENSES_DIR="${GL_REPO_ROOT}/lenses"
    GL_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/golden"
    GL_RESOURCES_DIR="${PROJECT_SOURCE_DIR}/resources"
    GL_SCHEMA_OUT_DIR="${CMAKE_CURRENT_BINARY_DIR}/schema_check"
)
gl_target_defaults(design_tests)
add_test(NAME design_tests COMMAND design_tests)
set_tests_properties(design_tests PROPERTIES FIXTURES_SETUP lens_files)

# The lenses design_tests wrote must match lenses/schema/lens.schema.json. The
# schema is draft 2020-12, so this check is Python (tools/validate_lens.py). It
# reports SKIPPED, never passed, when Python or jsonschema is missing.
# Prefer the Python on PATH, where pip installs go, over the registry.
set(Python3_FIND_REGISTRY LAST)
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
    add_test(NAME lens_schema
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tools/validate_lens.py
                ${GL_REPO_ROOT}/lenses/schema/lens.schema.json ${CMAKE_CURRENT_BINARY_DIR}/schema_check)
else()
    add_test(NAME lens_schema
        COMMAND ${CMAKE_COMMAND} -E echo "SKIPPED: Python 3 not found")
    set_tests_properties(lens_schema PROPERTIES DISABLED TRUE)
endif()
set_tests_properties(lens_schema PROPERTIES FIXTURES_REQUIRED lens_files SKIP_RETURN_CODE 77)

# Tests that need ImGui, OpenGL or OCIO.
if(GL_BUILD_APP)
    add_executable(ui_tests
        test_main.cpp
        ui/test_app_settings.cpp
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
