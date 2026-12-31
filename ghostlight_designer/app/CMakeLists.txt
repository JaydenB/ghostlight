add_executable(ghostlight_designer
    main.cpp
    app_window.cpp
    bench_runner.cpp
    flare_renderer.cpp
    ghost_drag.cpp
    lens_commands.cpp
    viewer_commands.cpp
    script_runner.cpp
    stb_impl.cpp
)
target_link_libraries(ghostlight_designer PRIVATE gl::panels stb_headers)
# HDR output needs a Metal layer, so only a Mac has it.
if(APPLE)
    target_sources(ghostlight_designer PRIVATE hdr_present_mac.mm)
    set_source_files_properties(hdr_present_mac.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    target_link_libraries(ghostlight_designer PRIVATE "-framework AppKit" "-framework IOSurface"
                                                      "-framework Metal" "-framework QuartzCore")
else()
    target_sources(ghostlight_designer PRIVATE hdr_present_none.cpp)
endif()
target_compile_definitions(ghostlight_designer PRIVATE
    GL_LENSES_DIR="${GL_REPO_ROOT}/lenses"
    GL_DESIGNER_DIR="${PROJECT_SOURCE_DIR}"
)
gl_target_defaults(ghostlight_designer)
# The glass and coating catalogues, next to the exe.
add_custom_command(TARGET ghostlight_designer POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory_if_different ${PROJECT_SOURCE_DIR}/resources
            $<TARGET_FILE_DIR:ghostlight_designer>/resources
)
set_target_properties(ghostlight_designer PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# The CUDA runtime and cuFFT are linked dynamically. Copy them next to the exe
# so it runs without the toolkit on PATH. NVIDIA redistribution terms apply.
if(GL_WITH_CUDA AND WIN32)
    # Take them from the toolkit the CUDA compiler belongs to, as the core
    # links; PATH may point at an older toolkit.
    set(_gl_cuda_bin "${GL_CUDA_BIN_DIR}")
    file(GLOB _gl_cuda_dlls
        "${_gl_cuda_bin}/cudart64_*.dll"
        "${_gl_cuda_bin}/cufft64_*.dll"
        "${_gl_cuda_bin}/x64/cudart64_*.dll"
        "${_gl_cuda_bin}/x64/cufft64_*.dll"
    )
    if(_gl_cuda_dlls)
        add_custom_command(TARGET ghostlight_designer POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different ${_gl_cuda_dlls}
                    $<TARGET_FILE_DIR:ghostlight_designer>
        )
    else()
        message(WARNING "CUDA runtime DLLs not found in ${GL_CUDA_BIN_DIR}")
    endif()
endif()
