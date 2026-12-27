# One folder per panel. Add its sources here and one line in register.cpp.
add_library(gl_panels STATIC
    register.cpp
)
add_library(gl::panels ALIAS gl_panels)
target_include_directories(gl_panels PUBLIC .)
target_link_libraries(gl_panels PUBLIC gl::ui)
gl_target_defaults(gl_panels)
