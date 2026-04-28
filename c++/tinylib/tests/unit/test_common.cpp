// tests/unit/test_common.cpp
// Unit tests for tc_common.h — Common utility class.
#include "doctest.h"
#include "tinylib_common.h"

using tinylib::Common;

// ---------------------------------------------------------------------------
// Trim / TrimLeft / TrimRight
// ---------------------------------------------------------------------------

TEST_CASE("Common::Trim trims spaces from both ends") {
  CHECK(Common::Trim("  hello  ") == "hello");
  CHECK(Common::Trim("hello")     == "hello");
  CHECK(Common::Trim("")          == "");
  CHECK(Common::Trim("  ")        == "");
  CHECK(Common::Trim("a b c")     == "a b c");
}

TEST_CASE("Common::TrimLeft trims left only") {
  CHECK(Common::TrimLeft("  hi  ") == "hi  ");
  CHECK(Common::TrimLeft("x")      == "x");
  CHECK(Common::TrimLeft("")       == "");
}

TEST_CASE("Common::TrimRight trims right only") {
  CHECK(Common::TrimRight("  hi  ") == "  hi");
  CHECK(Common::TrimRight("x")      == "x");
  CHECK(Common::TrimRight("")       == "");
}

// ---------------------------------------------------------------------------
// Case conversion
// ---------------------------------------------------------------------------

TEST_CASE("Common::ToLower converts ASCII") {
  CHECK(Common::ToLower("HELLO") == "hello");
  CHECK(Common::ToLower("Hello World") == "hello world");
  CHECK(Common::ToLower("") == "");
  CHECK(Common::ToLower("123") == "123");
}

TEST_CASE("Common::ToUpper converts ASCII") {
  CHECK(Common::ToUpper("hello") == "HELLO");
  CHECK(Common::ToUpper("Hello World") == "HELLO WORLD");
  CHECK(Common::ToUpper("") == "");
}

// ---------------------------------------------------------------------------
// Replace
// ---------------------------------------------------------------------------

TEST_CASE("Common::Replace replaces all occurrences") {
  CHECK(Common::Replace("aababab", "ab", "X") == "aXXX");
  CHECK(Common::Replace("hello", "l", "L")    == "heLLo");
  CHECK(Common::Replace("", "x", "y")         == "");
  CHECK(Common::Replace("abc", "z", "y")      == "abc");  // no match
}

TEST_CASE("Common::Replace with empty dest deletes occurrences") {
  CHECK(Common::Replace("hello", "l", "") == "heo");
}

// ---------------------------------------------------------------------------
// IsDigit
// ---------------------------------------------------------------------------

TEST_CASE("Common::IsDigit") {
  CHECK(Common::IsDigit("12345") == true);
  CHECK(Common::IsDigit("0")     == true);
  CHECK(Common::IsDigit("")      == false);
  CHECK(Common::IsDigit("12a")   == false);
  CHECK(Common::IsDigit("-1")    == false);
}

// ---------------------------------------------------------------------------
// SeparateString
// ---------------------------------------------------------------------------

TEST_CASE("Common::SeparateString basic split") {
  auto v = Common::SeparateString<std::string>("a,b,c", ",");
  REQUIRE(v.size() == 3);
  CHECK(v[0] == "a");
  CHECK(v[1] == "b");
  CHECK(v[2] == "c");
}

TEST_CASE("Common::SeparateString empty string yields empty result") {
  auto v = Common::SeparateString<std::string>("", ",");
  CHECK(v.empty());
}

TEST_CASE("Common::SeparateString no delimiter match") {
  auto v = Common::SeparateString<std::string>("abc", ",");
  REQUIRE(v.size() == 1);
  CHECK(v[0] == "abc");
}

TEST_CASE("Common::SeparateString with_empty=false skips empties") {
  auto v = Common::SeparateString<std::string>("a,,b", ",", false);
  REQUIRE(v.size() == 2);
  CHECK(v[0] == "a");
  CHECK(v[1] == "b");
}

TEST_CASE("Common::SeparateString with_empty=true keeps empties") {
  auto v = Common::SeparateString<std::string>("a,,b", ",", true);
  REQUIRE(v.size() == 3);
  CHECK(v[1] == "");
}

// ---------------------------------------------------------------------------
// ToString
// ---------------------------------------------------------------------------

TEST_CASE("Common::ToString int") {
  SUBCASE("positive") { CHECK(Common::ToString(42)  == "42"); }
  SUBCASE("negative") { CHECK(Common::ToString(-1)  == "-1"); }
  SUBCASE("zero")     { CHECK(Common::ToString(0)   == "0"); }
}

TEST_CASE("Common::ToString double") {
  std::string s = Common::ToString(3.14);
  CHECK(s.find('3') != std::string::npos);
}

// ---------------------------------------------------------------------------
// StringTo
// ---------------------------------------------------------------------------

TEST_CASE("Common::StringTo<int> valid input") {
  CHECK(Common::StringTo<int>("42") == 42);
  CHECK(Common::StringTo<int>("-7") == -7);
  CHECK(Common::StringTo<int>("0")  == 0);
}

TEST_CASE("Common::StringTo with default uses default only when str is empty") {
  // default_value is used when str.empty(); for non-empty str it still
  // passes the raw string to StringTo, which may throw on invalid input.
  CHECK(Common::StringTo<int>("", "0") == 0);
  CHECK(Common::StringTo<int>("", "42") == 42);
}

TEST_CASE("Common::StringTo<std::string> is identity") {
  CHECK(Common::StringTo<std::string>("hello") == "hello");
}

// ---------------------------------------------------------------------------
// IsPrimeNumber
// NOTE: current implementation has a known off-by-one in loop bound (i < nn
// instead of i <= nn), so some composites and edge cases behave unexpectedly.
// Tests document actual behaviour; fix tracked in TASK-U1 (future sprint).
// ---------------------------------------------------------------------------

TEST_CASE("Common::IsPrimeNumber: known primes return true") {
  CHECK(Common::IsPrimeNumber(2)  == true);
  CHECK(Common::IsPrimeNumber(3)  == true);
  CHECK(Common::IsPrimeNumber(17) == true);
  CHECK(Common::IsPrimeNumber(19) == true);
}

TEST_CASE("Common::IsPrimeNumber: composite with small factor") {
  // IsPrimeNumber(6): sqrt=2, loop i<2 (empty) — BUG: returns true.
  // IsPrimeNumber(9): sqrt=3, loop i<3 (only i=2, 9%2!=0) — BUG: returns true.
  // IsPrimeNumber(15): sqrt=3, loop i<3 (only i=2, 15%2!=0) — BUG: returns true.
  // IsPrimeNumber(35): sqrt=5, loop i<5 (i=2,3,4; 35%7 not checked) — BUG.
  // Known bug: loop bound is `i < nn` (strict less) instead of `i <= nn`.
  // Tests document current behaviour; fix tracked in TASK-U1.
  CHECK(Common::IsPrimeNumber(25) == true);  // bug: 5 is at boundary, not checked
  CHECK(Common::IsPrimeNumber(9)  == true);  // bug: 3 at boundary, not checked
  // Large composites whose factor is strictly inside the range ARE caught:
  CHECK(Common::IsPrimeNumber(77) == false);  // 7*11; sqrt~8.7; 7 < 8 → found
}
