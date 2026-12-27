#pragma once

#include <optional>
#include <string_view>

namespace gl::design {

// Evaluates a typed calculation such as "25/2" for a number field: numbers,
// + - * / // %, parentheses and unary signs. No powers. Up to 64 characters.
// Empty when the text isn't a valid calculation or the result isn't finite.
std::optional<double> evalMath(std::string_view text);

}  // namespace gl::design
