# Third-party code, pinned to exact versions and built from source.
# The first configure downloads these; later ones reuse build/<preset>/_deps.
include(FetchContent)

set(FETCHCONTENT_UPDATES_DISCONNECTED ON)

FetchContent_Declare(doctest
    URL      https://github.com/doctest/doctest/archive/refs/tags/v2.5.3.tar.gz
    URL_HASH SHA256=174ebc4e769928959614789c5b4e9c3d0a0f81a62bb608756b127bfebfb21331
)

if(GL_BUILD_TESTS)
    set(DOCTEST_NO_INSTALL ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(doctest)
endif()

if(NOT GL_BUILD_APP)
    return()
endif()

FetchContent_Declare(glfw
    URL      https://github.com/glfw/glfw/archive/refs/tags/3.4.tar.gz
    URL_HASH SHA256=c038d34200234d071fae9345bc455e4a8f2f544ab60150765d7704e08f3dac01
)
FetchContent_Declare(imgui  # docking branch
    URL      https://github.com/ocornut/imgui/archive/refs/tags/v1.93.1-docking.tar.gz
    URL_HASH SHA256=055a0b9023905e7ad9c0852706a7b19ca4cc8a34e56f4b25732edb9d8efda961
)
FetchContent_Declare(implot
    URL      https://github.com/epezent/implot/archive/refs/tags/v1.1.tar.gz
    URL_HASH SHA256=f13e1e111db2df1687e1568644429c2184eb5115867dc76bb0a8bd17a2e72ae8
)
# Native File Dialog Extended: zlib. The system's own open and save dialogs.
FetchContent_Declare(nfd
    URL      https://github.com/btzy/nativefiledialog-extended/archive/refs/tags/v1.4.1.tar.gz
    URL_HASH SHA256=4a01eafa921169f009f3e83bea8e287d9e5d0b94ca9064cf7f0a546652d7c884
)
FetchContent_Declare(stb
    URL      https://github.com/nothings/stb/archive/21866938dc8288aec83f31bb02e655a0d3847cd7.tar.gz
    URL_HASH SHA256=53acae7521c3456309e5ca44a738819040e2c458b1a8e808d2950abbea5e146c
)

# OpenColorIO: BSD-3-Clause. Static, library only. OCIO fetches its own
# dependencies (expat, yaml-cpp, pystring, Imath, zlib, minizip-ng), all
# permissive; see THIRD_PARTY_LICENSES.md.
FetchContent_Declare(ocio
    URL      https://github.com/AcademySoftwareFoundation/OpenColorIO/archive/refs/tags/v2.5.2.tar.gz
    URL_HASH SHA256=722601e01b78b7a12da4829cb450674935f404b0e508f3f20046fa77570e3272
)

set(GLFW_BUILD_DOCS     OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL        OFF CACHE BOOL "" FORCE)
set(NFD_BUILD_TESTS        OFF CACHE BOOL "" FORCE)
set(NFD_INSTALL            OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(glfw imgui implot stb nfd)

set(BUILD_SHARED_LIBS            OFF  CACHE BOOL   "" FORCE)
set(OCIO_BUILD_APPS              OFF  CACHE BOOL   "" FORCE)
set(OCIO_BUILD_TESTS             OFF  CACHE BOOL   "" FORCE)
set(OCIO_BUILD_GPU_TESTS         OFF  CACHE BOOL   "" FORCE)
set(OCIO_BUILD_PYTHON            OFF  CACHE BOOL   "" FORCE)
set(OCIO_BUILD_DOCS              OFF  CACHE BOOL   "" FORCE)
set(OCIO_BUILD_OPENFX            OFF  CACHE BOOL   "" FORCE)
set(OCIO_BUILD_NUKE              OFF  CACHE BOOL   "" FORCE)
set(OCIO_BUILD_JAVA              OFF  CACHE BOOL   "" FORCE)
set(OCIO_INSTALL_EXT_PACKAGES    ALL  CACHE STRING "" FORCE)
# OCIO sets CMAKE_CXX_STANDARD as a cache variable and fails if we already
# hold it as a normal one, so build it in a scope without ours (it uses 17).
function(gl_add_ocio)
    unset(CMAKE_CXX_STANDARD)
    FetchContent_MakeAvailable(ocio)
endfunction()
gl_add_ocio()

find_package(OpenGL REQUIRED)

# glad: the OpenGL loader generated into GLFW's source tree.
# (WTFPL or CC0) and Apache-2.0 for the Khronos parts.
add_library(glad_gl INTERFACE)
target_include_directories(glad_gl SYSTEM INTERFACE ${glfw_SOURCE_DIR}/deps)

# ImGui and ImPlot ship no CMake, so build them here. They live in ui/ only.
add_library(imgui_lib STATIC
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_demo.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp
    ${implot_SOURCE_DIR}/implot.cpp
    ${implot_SOURCE_DIR}/implot_items.cpp
    ${implot_SOURCE_DIR}/implot_demo.cpp
)
target_include_directories(imgui_lib SYSTEM PUBLIC
    ${imgui_SOURCE_DIR}
    ${imgui_SOURCE_DIR}/backends
    ${implot_SOURCE_DIR}
)
target_link_libraries(imgui_lib PUBLIC glfw OpenGL::GL)

add_library(stb_headers INTERFACE)
target_include_directories(stb_headers SYSTEM INTERFACE ${stb_SOURCE_DIR})
