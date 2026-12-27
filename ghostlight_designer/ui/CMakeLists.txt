# ImGui, ImPlot, the panel interface, shared controls and the OCIO display.
add_library(gl_ui STATIC
    src/app_settings.cpp
    src/commands.cpp
    src/drag_number.cpp
    src/file_dialog.cpp
    src/gl_loader.cpp
    src/layer_mix.cpp
    src/ocio_display.cpp
    src/pickers.cpp
    src/ui.cpp
)
add_library(gl::ui ALIAS gl_ui)
target_include_directories(gl_ui PUBLIC include)
target_link_libraries(gl_ui
    PUBLIC gl::design imgui_lib glad_gl
    PRIVATE OpenColorIO nfd
)
gl_target_defaults(gl_ui)
