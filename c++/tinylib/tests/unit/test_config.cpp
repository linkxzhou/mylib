// tests/unit/test_config.cpp
// Unit tests for tc_config.h — Configuration file reader.
//
// Config format:
//   <DomainName>
//     key=value
//     <SubDomain>
//       key=value
//     </SubDomain>
//   </DomainName>
// Access: config.Get("/DomainName/<key>")
//         config.Get("/DomainName/SubDomain/<key>")
#include "doctest.h"
#include "tinylib_config.h"

#include <map>
#include <string>
#include <vector>

using tinylib::Config;
using tinylib::ConfigDomain;
using tinylib::ConfigException;
using tinylib::ConfigNoParamException;

// ---------------------------------------------------------------------------
// ConfigException
// ---------------------------------------------------------------------------

TEST_CASE("ConfigException: construction with message") {
  ConfigException ex("config error");
  CHECK(std::string(ex.what()).find("config error") != std::string::npos);
}

TEST_CASE("ConfigException: construction with message and error code") {
  ConfigException ex("config error", 42);
  CHECK(std::string(ex.what()).find("config error") != std::string::npos);
}

TEST_CASE("ConfigNoParamException: construction with message") {
  ConfigNoParamException ex("param not found");
  CHECK(std::string(ex.what()).find("param not found") != std::string::npos);
}

// ---------------------------------------------------------------------------
// Config constants
// ---------------------------------------------------------------------------

TEST_CASE("Config: domain separator is '/'") {
  CHECK(tinylib::kConfigDomainSeparator == '/');
}

TEST_CASE("Config: param begin is '<'") {
  CHECK(tinylib::kConfigParamBegin == '<');
}

TEST_CASE("Config: param end is '>'") {
  CHECK(tinylib::kConfigParamEnd == '>');
}

// ---------------------------------------------------------------------------
// ConfigDomain::ParseDomainName
// ---------------------------------------------------------------------------

TEST_CASE("ConfigDomain: ParseDomainName parses simple path") {
  auto dp = ConfigDomain::ParseDomainName("/Main<Param>", true);
  CHECK(dp.domains_.empty() == false);
}

// ---------------------------------------------------------------------------
// Config parsing with correct format
// ---------------------------------------------------------------------------

TEST_CASE("Config: ParseString with single domain and params") {
  Config config;
  config.ParseString(
    "<Main>\n"
    "name=test_value\n"
    "</Main>\n"
  );
  std::string value = config.Get("/Main/<name>");
  CHECK(value == "test_value");
}

TEST_CASE("Config: Get with default value returns default when not found") {
  Config config;
  config.ParseString(
    "<Main>\n"
    "key=val\n"
    "</Main>\n"
  );
  std::string value = config.Get("/Main/<nonexistent>", "default");
  CHECK(value == "default");
}

TEST_CASE("Config: Get returns empty string when not found without default") {
  Config config;
  config.ParseString(
    "<Main>\n"
    "key=val\n"
    "</Main>\n"
  );
  std::string value = config.Get("/Main/<nonexistent>");
  CHECK(value == "");
}

// ---------------------------------------------------------------------------
// Config nested domains
// ---------------------------------------------------------------------------

TEST_CASE("Config: parse nested domain") {
  Config config;
  config.ParseString(
    "<Main>\n"
    "<server>\n"
    "host=localhost\n"
    "port=8080\n"
    "</server>\n"
    "</Main>\n"
  );
  std::string host = config.Get("/Main/server/<host>");
  CHECK(host == "localhost");
  std::string port = config.Get("/Main/server/<port>");
  CHECK(port == "8080");
}

// ---------------------------------------------------------------------------
// Config GetDomainMap
// ---------------------------------------------------------------------------

TEST_CASE("Config: GetDomainMap returns parameters") {
  Config config;
  config.ParseString(
    "<Main>\n"
    "key1=val1\n"
    "key2=val2\n"
    "</Main>\n"
  );
  std::map<std::string, std::string> m;
  bool found = config.GetDomainMap("/Main", m);
  CHECK(found == true);
  CHECK(m.size() >= 2);
  CHECK(m["key1"] == "val1");
  CHECK(m["key2"] == "val2");
}

// ---------------------------------------------------------------------------
// Config GetDomainVector
// ---------------------------------------------------------------------------

TEST_CASE("Config: GetDomainVector returns subdomain names under a domain") {
  Config config;
  config.ParseString(
    "<Main>\n"
    "<group1>\n"
    "name=first\n"
    "</group1>\n"
    "<group2>\n"
    "name=second\n"
    "</group2>\n"
    "</Main>\n"
  );
  // GetDomainVector("/Main") returns the subdomain names under Main
  std::vector<std::string> subs = config.GetDomainVector("/Main");
  CHECK(subs.size() == 2);
  CHECK(subs[0] == "group1");
  CHECK(subs[1] == "group2");
}

TEST_CASE("Config: GetDomainVector returns empty for leaf domain") {
  Config config;
  config.ParseString(
    "<Main>\n"
    "<item>\n"
    "name=first\n"
    "</item>\n"
    "</Main>\n"
  );
  // /Main/item is a leaf domain with no subdomains
  std::vector<std::string> items = config.GetDomainVector("/Main/item");
  CHECK(items.empty() == true);
}

// ---------------------------------------------------------------------------
// Config HasDomainVector
// ---------------------------------------------------------------------------

TEST_CASE("Config: HasDomainVector returns true for existing domain") {
  Config config;
  config.ParseString("<Main>\nkey=val\n</Main>\n");
  CHECK(config.HasDomainVector("/Main") == true);
}

TEST_CASE("Config: HasDomainVector returns false for nonexistent domain") {
  Config config;
  config.ParseString("<Main>\nkey=val\n</Main>\n");
  CHECK(config.HasDomainVector("/nonexistent") == false);
}

// ---------------------------------------------------------------------------
// Config operator[]
// ---------------------------------------------------------------------------

TEST_CASE("Config: operator[] returns parameter value") {
  Config config;
  config.ParseString("<Main>\nname=test\n</Main>\n");
  std::string value = config["/Main/<name>"];
  CHECK(value == "test");
}

// ---------------------------------------------------------------------------
// Config ParseString from string
// ---------------------------------------------------------------------------

TEST_CASE("Config: ParseString from string") {
  Config config;
  config.ParseString(
    "<Main>\n"
    "key=value\n"
    "</Main>\n"
  );
  std::string value = config.Get("/Main/<key>");
  CHECK(value == "value");
}
