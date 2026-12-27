#pragma once

#include <filesystem>

namespace gl::test {

inline std::filesystem::path lensDir() {
    return GL_LENSES_DIR;
}
inline std::filesystem::path helios() {
    return lensDir() / "Helios44.lens";
}
inline std::filesystem::path venus() {
    return lensDir() / "anamorphic" / "Sirui_Venus_50mm_T2.9_1.6X_US20220196995A1.lens";
}

}  // namespace gl::test
