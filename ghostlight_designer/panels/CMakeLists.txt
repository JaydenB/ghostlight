# One folder per panel. Add its sources here and one line in register.cpp.
add_library(gl_panels STATIC
    register.cpp
    ghosts/ghosts_panel.cpp
    optical_design_editor/optical_design_editor_panel.cpp
    properties/properties_panel.cpp
    source_flare/ghost_overlay.cpp
    source_flare/source_flare_panel.cpp
    spot_diagram/spot_diagram_panel.cpp
    system_properties/system_properties_panel.cpp
    viewport/viewport_panel.cpp
)
add_library(gl::panels ALIAS gl_panels)
target_include_directories(gl_panels PUBLIC .)
target_link_libraries(gl_panels PUBLIC gl::ui)
gl_target_defaults(gl_panels)
