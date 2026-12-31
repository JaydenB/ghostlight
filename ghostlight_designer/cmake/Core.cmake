# gl::core: the ghostlight core, read from ../ghostlight and never edited here.
#
# The core's own CMake builds it either way (its GHOSTLIGHT_CUDA option):
# With CUDA: the full ghostlight_core target, renderers included (on Metal on a Mac).
# Without:   ghostlight_core_cpu, the CPU half only (SPEC section 3).
# Exactly one of the two is ever linked, as ghostlight::core.

set(GHOSTLIGHT_CUDA ${GL_WITH_CUDA})
add_subdirectory("${GL_CORE_DIR}" "${CMAKE_BINARY_DIR}/ghostlight_core")

if(GL_WITH_CUDA AND NOT APPLE)
    # The CUDA compiler is only defined in the core's directory scope. Its bin
    # folder holds the runtime DLLs the app ships next to itself.
    get_directory_property(_gl_cuda_compiler DIRECTORY "${GL_CORE_DIR}"
                           DEFINITION CMAKE_CUDA_COMPILER)
    get_filename_component(GL_CUDA_BIN_DIR "${_gl_cuda_compiler}" DIRECTORY)
endif()

# The core brings its own include folders (as system includes); this adds the
# Designer's flag for whether a renderer is present.
add_library(gl_core INTERFACE)
add_library(gl::core ALIAS gl_core)
target_link_libraries(gl_core INTERFACE ghostlight::core)
target_compile_definitions(gl_core INTERFACE $<$<BOOL:${GL_WITH_CUDA}>:GL_HAVE_CUDA=1>)
