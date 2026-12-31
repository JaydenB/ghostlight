cmake_minimum_required(VERSION 3.25)
# The Metal renderers need macOS 14. Must precede project().
set(CMAKE_OSX_DEPLOYMENT_TARGET "14.0" CACHE STRING "Minimum macOS version")
project(ghostlight_designer LANGUAGES CXX C)
if(APPLE)
    # Here, not only in the core: a language must be enabled in the top folder
    # for targets below it to link.
    enable_language(OBJC OBJCXX)
endif()

option(GL_WITH_CUDA    "Link the full GPU core: CUDA, or Metal on a Mac (off: CPU-only core sources)" ON)
option(GL_BUILD_TESTS  "Build the C++ tests"                                  ON)
option(GL_BUILD_APP    "Build the ImGui app"                                  ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# The core forces the release DLL runtime in every configuration; match it or
# Debug builds fail to link against it.
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")

# ARM compilers fuse a*b+c by default, which rounds differently from the x64
# builds the golden numbers come from.
if(NOT MSVC)
    add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:-ffp-contract=off>)
endif()

get_filename_component(GL_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
set(GL_CORE_DIR "${GL_REPO_ROOT}/ghostlight")

# Warnings and defines for our own targets (never applied to the core).
function(gl_target_defaults target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive- /utf-8)
        target_compile_definitions(${target} PRIVATE
            NOMINMAX _USE_MATH_DEFINES WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra)
    endif()
endfunction()

include(cmake/Core.cmake)
include(cmake/Dependencies.cmake)
include(cmake/Settings.cmake)

add_subdirectory(design)

if(GL_BUILD_APP)
    add_subdirectory(ui)
    add_subdirectory(panels)
    add_subdirectory(app)
endif()

if(GL_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
