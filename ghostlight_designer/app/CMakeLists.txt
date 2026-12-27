add_executable(ghostlight_designer
    main.cpp
    app_window.cpp
    stb_impl.cpp
)
target_link_libraries(ghostlight_designer PRIVATE gl::panels stb_headers)
gl_target_defaults(ghostlight_designer)
set_target_properties(ghostlight_designer PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
