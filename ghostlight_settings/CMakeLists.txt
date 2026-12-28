cmake_minimum_required(VERSION 3.18)
project(ghostlight_settings LANGUAGES CXX)

# ghostlight_settings: every render setting, declared once in parameters.jsonc,
# for every Ghostlight host (the Designer now; the Nuke and OpenFX plugins
# later). C++17 so the Nuke build can use it. No UI code.
#
# The host adds the core first (add_subdirectory(ghostlight)), so
# ghostlight::core exists here, CUDA build or CPU-only.
if(NOT TARGET ghostlight::core)
    message(FATAL_ERROR "ghostlight_settings needs ghostlight::core: add ../ghostlight first")
endif()

# gls_embed turns parameters.jsonc into the generated headers at build time,
# and fails the build, naming the row, if the file has a mistake.
add_executable(gls_embed tools/gls_embed.cpp)
target_include_directories(gls_embed PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../ghostlight/third_party")
target_compile_features(gls_embed PRIVATE cxx_std_17)

set(_gls_gen "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(_gls_out "${_gls_gen}/ghostlight/settings")
file(MAKE_DIRECTORY "${_gls_out}")
add_custom_command(
    OUTPUT "${_gls_out}/parameters_defaults.h" "${_gls_out}/parameters_text.h"
    COMMAND gls_embed "${CMAKE_CURRENT_SOURCE_DIR}/parameters.jsonc" "${_gls_out}"
    DEPENDS gls_embed "${CMAKE_CURRENT_SOURCE_DIR}/parameters.jsonc"
    COMMENT "Reading parameters.jsonc"
    VERBATIM)

add_library(ghostlight_settings STATIC
    src/bindings.cpp
    src/flare_config.cpp
    src/lens_overrides.cpp
    src/quality.cpp
    src/registry.cpp
    src/settings_json.cpp
    src/source_sampling.cpp
    "${_gls_out}/parameters_defaults.h"
    "${_gls_out}/parameters_text.h"
)
add_library(ghostlight::settings ALIAS ghostlight_settings)
target_include_directories(ghostlight_settings PUBLIC include "${_gls_gen}")
target_link_libraries(ghostlight_settings PUBLIC ghostlight::core)
target_compile_features(ghostlight_settings PUBLIC cxx_std_17)
if(MSVC)
    target_compile_options(ghostlight_settings PRIVATE /W4 /permissive- /utf-8)
    target_compile_definitions(ghostlight_settings PRIVATE NOMINMAX _USE_MATH_DEFINES)
else()
    target_compile_options(ghostlight_settings PRIVATE -Wall -Wextra)
endif()

# Tests, when the host has doctest (the Designer fetches it).
if(TARGET doctest::doctest)
    add_executable(settings_tests tests/test_main.cpp tests/test_registry.cpp)
    target_link_libraries(settings_tests PRIVATE ghostlight::settings doctest::doctest)
    if(MSVC)
        target_compile_options(settings_tests PRIVATE /W4 /permissive- /utf-8)
    endif()
endif()
