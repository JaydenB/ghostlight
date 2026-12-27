# gl::core: the frozen ghostlight core, read from ../ghostlight and never edited.
#
# With CUDA: the core's own ghostlight_core target, unchanged.
# Without:   its CPU sources compiled into ghostlight_core_cpu (SPEC section 3).
# Exactly one of the two is ever linked.

if(GL_WITH_CUDA)
    add_subdirectory("${GL_CORE_DIR}" "${CMAKE_BINARY_DIR}/ghostlight_core")
    set(_gl_core_target ghostlight_core)
    # The CUDA compiler is only defined in the core's directory scope. Its bin
    # folder holds the runtime DLLs the app ships next to itself.
    get_directory_property(_gl_cuda_compiler DIRECTORY "${GL_CORE_DIR}"
                           DEFINITION CMAKE_CUDA_COMPILER)
    get_filename_component(GL_CUDA_BIN_DIR "${_gl_cuda_compiler}" DIRECTORY)
else()
    add_library(ghostlight_core_cpu STATIC
        "${GL_CORE_DIR}/src/optical_system.cpp"
        "${GL_CORE_DIR}/src/trace.cpp"
        "${GL_CORE_DIR}/src/ghost.cpp"
        "${GL_CORE_DIR}/src/lens_calibration.cpp"
        "${GL_CORE_DIR}/src/spectral.cpp"
        "${GL_CORE_DIR}/src/aperture_sdf.cpp"
        "${GL_CORE_DIR}/src/spawn_probe.cpp"
        "${GL_CORE_DIR}/src/source_map.cpp"  # not in SPEC section 3: light angle solve
    )
    # Same language level and settings the core builds itself with.
    set_target_properties(ghostlight_core_cpu PROPERTIES
        CXX_STANDARD 17
        POSITION_INDEPENDENT_CODE ON
    )
    target_include_directories(ghostlight_core_cpu PRIVATE
        "${GL_CORE_DIR}/src"
        "${GL_CORE_DIR}/third_party"
    )
    if(WIN32)
        target_compile_definitions(ghostlight_core_cpu PRIVATE
            NOMINMAX _USE_MATH_DEFINES WIN32_LEAN_AND_MEAN)
    endif()
    if(MSVC)
        target_compile_options(ghostlight_core_cpu PRIVATE /W3)
    else()
        target_compile_options(ghostlight_core_cpu PRIVATE
            -Wall -Wno-deprecated-declarations -Wno-unused-variable -Wno-class-memaccess)
    endif()
    set(_gl_core_target ghostlight_core_cpu)
endif()

# The core keeps its include paths private, so expose them here.
add_library(gl_core INTERFACE)
add_library(gl::core ALIAS gl_core)
target_link_libraries(gl_core INTERFACE ${_gl_core_target})
target_include_directories(gl_core SYSTEM INTERFACE
    "${GL_CORE_DIR}/src"
    "${GL_CORE_DIR}/third_party"
)
target_compile_definitions(gl_core INTERFACE $<$<BOOL:${GL_WITH_CUDA}>:GL_HAVE_CUDA=1>)
