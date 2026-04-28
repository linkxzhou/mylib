// tests/unit/test_option.cpp
// Unit tests for q_option.h — Command-line argument parser.
#include "doctest.h"
#include "tinylib_option.h"

using tinylib::Option;

TEST_CASE("Option: decode long options with values") {
  Option opt;
  const char* argv[] = {"prog", "--name=alice", "--count=42"};
  opt.Decode(3, const_cast<char**>(argv));

  CHECK(opt.HasParam("name") == true);
  CHECK(opt.GetValue("name") == "alice");
  CHECK(opt.HasParam("count") == true);
  CHECK(opt.GetValue("count") == "42");
}

TEST_CASE("Option: decode long options without values") {
  Option opt;
  const char* argv[] = {"prog", "--verbose", "--debug"};
  opt.Decode(3, const_cast<char**>(argv));

  CHECK(opt.HasParam("verbose") == true);
  CHECK(opt.GetValue("verbose") == "");
  CHECK(opt.HasParam("debug") == true);
  CHECK(opt.GetValue("debug") == "");
}

TEST_CASE("Option: mixed options and standalone arguments") {
  Option opt;
  const char* argv[] = {"prog", "--config=my.conf", "input.txt", "--verbose", "output.txt"};
  opt.Decode(5, const_cast<char**>(argv));

  CHECK(opt.HasParam("config") == true);
  CHECK(opt.GetValue("config") == "my.conf");
  CHECK(opt.HasParam("verbose") == true);

  const auto& singles = opt.GetSingle();
  REQUIRE(singles.size() == 2);
  CHECK(singles[0] == "input.txt");
  CHECK(singles[1] == "output.txt");
}

TEST_CASE("Option: HasParam returns false for missing parameter") {
  Option opt;
  const char* argv[] = {"prog", "--exists=true"};
  opt.Decode(2, const_cast<char**>(argv));

  CHECK(opt.HasParam("exists") == true);
  CHECK(opt.HasParam("missing") == false);
}

TEST_CASE("Option: GetValue returns empty string for missing parameter") {
  Option opt;
  const char* argv[] = {"prog", "--name=bob"};
  opt.Decode(2, const_cast<char**>(argv));

  CHECK(opt.GetValue("nonexistent") == "");
}

TEST_CASE("Option: decode empty arguments") {
  Option opt;
  const char* argv[] = {"prog"};
  opt.Decode(1, const_cast<char**>(argv));

  CHECK(opt.GetMulti().empty() == true);
  CHECK(opt.GetSingle().empty() == true);
}

TEST_CASE("Option: repeated decode clears previous state") {
  Option opt;
  const char* argv1[] = {"prog", "--first=1"};
  opt.Decode(2, const_cast<char**>(argv1));
  CHECK(opt.HasParam("first") == true);

  const char* argv2[] = {"prog", "--second=2"};
  opt.Decode(2, const_cast<char**>(argv2));
  CHECK(opt.HasParam("first") == false);
  CHECK(opt.HasParam("second") == true);
}

TEST_CASE("Option: GetMulti returns all parameters") {
  Option opt;
  const char* argv[] = {"prog", "--a=1", "--b=2"};
  opt.Decode(3, const_cast<char**>(argv));

  const auto& params = opt.GetMulti();
  CHECK(params.at("a") == "1");
  CHECK(params.at("b") == "2");
}

TEST_CASE("Q_Option alias compiles") {
  tinylib::Q_Option opt;
  (void)opt;
}
