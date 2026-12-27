# ImGui, ImPlot, the panel interface and shared controls.
add_library(gl_ui STATIC
    src/ui.cpp
)
add_library(gl::ui ALIAS gl_ui)
target_include_directories(gl_ui PUBLIC include)
target_link_libraries(gl_ui PUBLIC gl::design imgui_lib)
gl_target_defaults(gl_ui)
