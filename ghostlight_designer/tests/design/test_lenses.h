#pragma once

#include <algorithm>
#include <filesystem>
#include <vector>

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

// Every .lens file under lenses/, including experiments/, sorted by path.
inline std::vector<std::filesystem::path> libraryLenses() {
    std::vector<std::filesystem::path> out;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(lensDir()))
        if (entry.is_regular_file() && entry.path().extension() == ".lens")
            out.push_back(entry.path());
    std::sort(out.begin(), out.end());
    return out;
}

}  // namespace gl::test
