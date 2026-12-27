#include <doctest/doctest.h>

#include "gl/design/math_expr.h"

using gl::design::evalMath;

TEST_CASE("Typed maths: numbers and the four operations") {
    CHECK(evalMath("12") == doctest::Approx(12.0));
    CHECK(evalMath(" 12.5 ") == doctest::Approx(12.5));
    CHECK(evalMath("25/2") == doctest::Approx(12.5));
    CHECK(evalMath("12*2") == doctest::Approx(24.0));
    CHECK(evalMath("1+2*3") == doctest::Approx(7.0));
    CHECK(evalMath("(1+2)*3") == doctest::Approx(9.0));
    CHECK(evalMath("10-4-3") == doctest::Approx(3.0));
    CHECK(evalMath("2e1") == doctest::Approx(20.0));
    CHECK(evalMath("1.5E-1") == doctest::Approx(0.15));
    CHECK(evalMath("7%3") == doctest::Approx(1.0));
    CHECK(evalMath("7//2") == doctest::Approx(3.0));
}

TEST_CASE("Typed maths: a leading minus is a negative number, not a relative edit") {
    CHECK(evalMath("-5") == doctest::Approx(-5.0));
    CHECK(evalMath("--5") == doctest::Approx(5.0));
    CHECK(evalMath("-(2+3)") == doctest::Approx(-5.0));
    CHECK(evalMath("+4") == doctest::Approx(4.0));
}

TEST_CASE("Typed maths: anything else is refused") {
    CHECK_FALSE(evalMath(""));
    CHECK_FALSE(evalMath("   "));
    CHECK_FALSE(evalMath("2**3"));  // no powers
    CHECK_FALSE(evalMath("abc"));
    CHECK_FALSE(evalMath("1/0"));  // not finite
    CHECK_FALSE(evalMath("(1+2"));
    CHECK_FALSE(evalMath("1+"));
    CHECK_FALSE(evalMath("1 2"));
    CHECK_FALSE(evalMath(std::string(65, '1')));  // too long
}
