# ghostlight::settings: every render setting, declared once in
# ../ghostlight_settings/parameters.jsonc and shared with the plugins.
# After Core.cmake (it links the core) and Dependencies.cmake (its tests use
# doctest).
add_subdirectory("${GL_REPO_ROOT}/ghostlight_settings" "${CMAKE_BINARY_DIR}/ghostlight_settings")
