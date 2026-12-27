#include "gl/design/math_expr.h"

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <string>

namespace gl::design {

namespace {

constexpr size_t kMaxLength = 64;

// Recursive descent over:
//   expr   := term (('+' | '-') term)*
//   term   := unary (('*' | '/' | '//' | '%') unary)*
//   unary  := ('+' | '-') unary | number | '(' expr ')'
class Parser {
public:
    explicit Parser(std::string_view s) : s_(s) {}

    std::optional<double> run() {
        auto v = expr();
        skip();
        if (!v || pos_ != s_.size()) return std::nullopt;
        return v;
    }

private:
    void skip() {
        while (pos_ < s_.size() && s_[pos_] == ' ') ++pos_;
    }
    bool peek(char c) {
        skip();
        return pos_ < s_.size() && s_[pos_] == c;
    }

    std::optional<double> expr() {
        auto v = term();
        while (v) {
            if (peek('+')) {
                ++pos_;
                auto r = term();
                if (!r) return std::nullopt;
                *v += *r;
            } else if (peek('-')) {
                ++pos_;
                auto r = term();
                if (!r) return std::nullopt;
                *v -= *r;
            } else {
                break;
            }
        }
        return v;
    }

    std::optional<double> term() {
        auto v = unary();
        while (v) {
            skip();
            if (pos_ >= s_.size()) break;
            const char c = s_[pos_];
            if (c == '*') {
                if (pos_ + 1 < s_.size() && s_[pos_ + 1] == '*') return std::nullopt;  // no powers
                ++pos_;
                auto r = unary();
                if (!r) return std::nullopt;
                *v *= *r;
            } else if (c == '/') {
                const bool floorDiv = pos_ + 1 < s_.size() && s_[pos_ + 1] == '/';
                pos_ += floorDiv ? 2 : 1;
                auto r = unary();
                if (!r) return std::nullopt;
                *v = floorDiv ? std::floor(*v / *r) : *v / *r;
            } else if (c == '%') {
                ++pos_;
                auto r = unary();
                if (!r) return std::nullopt;
                *v = std::fmod(*v, *r);
            } else {
                break;
            }
        }
        return v;
    }

    std::optional<double> unary() {
        if (peek('+')) {
            ++pos_;
            return unary();
        }
        if (peek('-')) {
            ++pos_;
            auto v = unary();
            if (v) *v = -*v;
            return v;
        }
        if (peek('(')) {
            ++pos_;
            auto v = expr();
            if (!v || !peek(')')) return std::nullopt;
            ++pos_;
            return v;
        }
        return number();
    }

    std::optional<double> number() {
        skip();
        const size_t start = pos_;
        while (pos_ < s_.size() &&
               (std::isdigit(static_cast<unsigned char>(s_[pos_])) || s_[pos_] == '.'))
            ++pos_;
        if (pos_ == start) return std::nullopt;
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            size_t p = pos_ + 1;
            if (p < s_.size() && (s_[p] == '+' || s_[p] == '-')) ++p;
            if (p < s_.size() && std::isdigit(static_cast<unsigned char>(s_[p]))) {
                while (p < s_.size() && std::isdigit(static_cast<unsigned char>(s_[p]))) ++p;
                pos_ = p;
            }
        }
        const std::string text(s_.substr(start, pos_ - start));
        char* end = nullptr;
        const double v = std::strtod(text.c_str(), &end);
        if (end != text.c_str() + text.size()) return std::nullopt;
        return v;
    }

    std::string_view s_;
    size_t pos_ = 0;
};

}  // namespace

std::optional<double> evalMath(std::string_view text) {
    if (text.size() > kMaxLength) return std::nullopt;
    for (char c : text)
        if (!(std::isdigit(static_cast<unsigned char>(c)) ||
              std::string_view(" .eE+-*/%()").find(c) != std::string_view::npos))
            return std::nullopt;
    auto v = Parser(text).run();
    if (!v || !std::isfinite(*v)) return std::nullopt;
    return v;
}

}  // namespace gl::design
