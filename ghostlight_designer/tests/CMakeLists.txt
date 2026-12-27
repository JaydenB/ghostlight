add_executable(design_tests
    test_main.cpp
    design/test_core_link.cpp
)
target_link_libraries(design_tests PRIVATE gl::design doctest::doctest)
target_compile_definitions(design_tests PRIVATE
    GL_LENSES_DIR="${GL_REPO_ROOT}/lenses"
)
gl_target_defaults(design_tests)

add_test(NAME design_tests COMMAND design_tests)
