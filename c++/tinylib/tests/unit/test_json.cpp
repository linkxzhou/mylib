// tests/unit/test_json.cpp
// Unit tests for q_json.h — JSON parsing and serialization.
#include "doctest.h"
#include "tinylib_json.h"

#include <sstream>
#include <string>

using tinylib::Json;
using tinylib::JsonValue;
using tinylib::JsonValuePtr;
using tinylib::JsonValueObjPtr;
using tinylib::JsonValueArrayPtr;
using tinylib::JsonValueStringPtr;
using tinylib::JsonValueNumPtr;
using tinylib::JsonValueBooleanPtr;
using tinylib::JsonException;

// ---------------------------------------------------------------------------
// Basic type checks
// ---------------------------------------------------------------------------

TEST_CASE("JsonValue: null pointer is null string") {
  JsonValuePtr p;
  CHECK(!p);
  std::string s = Json::writeValue(p);
  CHECK(s == "null");
}

// ---------------------------------------------------------------------------
// String values
// ---------------------------------------------------------------------------

TEST_CASE("Json: parse simple string") {
  JsonValuePtr p = Json::getValue("\"hello\"");
  CHECK(p->getType() == tinylib::kJsonTypeString);
}

TEST_CASE("Json: write simple string") {
  JsonValuePtr p = Json::getValue("\"hello\"");
  std::string s = Json::writeValue(p);
  CHECK(s.find("hello") != std::string::npos);
}

TEST_CASE("Json: parse empty string value") {
  JsonValuePtr p = Json::getValue("\"\"");
  CHECK(p->getType() == tinylib::kJsonTypeString);
}

TEST_CASE("Json: parse string with escape sequences") {
  JsonValuePtr p = Json::getValue("\"line1\\nline2\"");
  CHECK(p->getType() == tinylib::kJsonTypeString);
  std::string s = Json::writeValue(p);
  CHECK(s.find("\\n") != std::string::npos);
}

// ---------------------------------------------------------------------------
// Number values
// ---------------------------------------------------------------------------

TEST_CASE("Json: parse integer") {
  JsonValuePtr p = Json::getValue("42");
  CHECK(p->getType() == tinylib::kJsonTypeNum);
  JsonValueNumPtr num = JsonValueNumPtr::DynamicCast(p);
  CHECK(num->value == doctest::Approx(42.0));
}

TEST_CASE("Json: parse negative number") {
  JsonValuePtr p = Json::getValue("-3");
  CHECK(p->getType() == tinylib::kJsonTypeNum);
  JsonValueNumPtr num = JsonValueNumPtr::DynamicCast(p);
  CHECK(num->value == doctest::Approx(-3.0));
}

TEST_CASE("Json: parse float") {
  JsonValuePtr p = Json::getValue("3.14");
  CHECK(p->getType() == tinylib::kJsonTypeNum);
  JsonValueNumPtr num = JsonValueNumPtr::DynamicCast(p);
  CHECK(num->value == doctest::Approx(3.14));
}

TEST_CASE("Json: parse zero") {
  JsonValuePtr p = Json::getValue("0");
  CHECK(p->getType() == tinylib::kJsonTypeNum);
}

// ---------------------------------------------------------------------------
// Boolean values
// ---------------------------------------------------------------------------

TEST_CASE("Json: parse true") {
  JsonValuePtr p = Json::getValue("true");
  CHECK(p->getType() == tinylib::kJsonTypeBoolean);
  JsonValueBooleanPtr b = JsonValueBooleanPtr::DynamicCast(p);
  CHECK(b->value == true);
}

TEST_CASE("Json: parse false") {
  JsonValuePtr p = Json::getValue("false");
  CHECK(p->getType() == tinylib::kJsonTypeBoolean);
  JsonValueBooleanPtr b = JsonValueBooleanPtr::DynamicCast(p);
  CHECK(b->value == false);
}

// ---------------------------------------------------------------------------
// Null value
// ---------------------------------------------------------------------------

TEST_CASE("Json: parse null") {
  JsonValuePtr p = Json::getValue("null");
  CHECK(!p);  // AutoPtr evaluates to false for null
}

// ---------------------------------------------------------------------------
// Object values
// ---------------------------------------------------------------------------

TEST_CASE("Json: parse empty object") {
  JsonValuePtr p = Json::getValue("{}");
  CHECK(p->getType() == tinylib::kJsonTypeObj);
}

TEST_CASE("Json: parse simple object with one key") {
  JsonValuePtr p = Json::getValue("{\"key\":\"value\"}");
  CHECK(p->getType() == tinylib::kJsonTypeObj);
  JsonValueObjPtr obj = JsonValueObjPtr::DynamicCast(p);
  CHECK(obj->value.find("key") != obj->value.end());
}

TEST_CASE("Json: write empty object") {
  JsonValuePtr p = Json::getValue("{}");
  std::string s = Json::writeValue(p);
  CHECK(s.find("{") != std::string::npos);
  CHECK(s.find("}") != std::string::npos);
}

// ---------------------------------------------------------------------------
// Array values
// ---------------------------------------------------------------------------

TEST_CASE("Json: parse empty array") {
  JsonValuePtr p = Json::getValue("[]");
  CHECK(p->getType() == tinylib::kJsonTypeArray);
}

TEST_CASE("Json: parse array with one element") {
  JsonValuePtr p = Json::getValue("[42]");
  CHECK(p->getType() == tinylib::kJsonTypeArray);
}

TEST_CASE("Json: parse array with multiple elements") {
  JsonValuePtr p = Json::getValue("[1,2,3]");
  CHECK(p->getType() == tinylib::kJsonTypeArray);
}

TEST_CASE("Json: write empty array") {
  JsonValuePtr p = Json::getValue("[]");
  std::string s = Json::writeValue(p);
  CHECK(s.find("[") != std::string::npos);
  CHECK(s.find("]") != std::string::npos);
}

// ---------------------------------------------------------------------------
// Nested structures
// ---------------------------------------------------------------------------

TEST_CASE("Json: parse nested object in array") {
  JsonValuePtr p = Json::getValue("[{\"a\":1}]");
  CHECK(p->getType() == tinylib::kJsonTypeArray);
}

TEST_CASE("Json: parse object with multiple types") {
  JsonValuePtr p = Json::getValue("{\"int\":1,\"str\":\"hi\",\"bool\":true}");
  CHECK(p->getType() == tinylib::kJsonTypeObj);
  JsonValueObjPtr obj = JsonValueObjPtr::DynamicCast(p);
  CHECK(obj->value.find("int") != obj->value.end());
  CHECK(obj->value.find("str") != obj->value.end());
  CHECK(obj->value.find("bool") != obj->value.end());
}

// ---------------------------------------------------------------------------
// Error handling
// ---------------------------------------------------------------------------

TEST_CASE("Json: invalid JSON throws exception") {
  CHECK_THROWS_AS(Json::getValue("invalid"), JsonException);
}

TEST_CASE("Json: unclosed object throws exception") {
  CHECK_THROWS_AS(Json::getValue("{\"a\":"), JsonException);
}

TEST_CASE("Json: unclosed array throws exception") {
  CHECK_THROWS_AS(Json::getValue("["), JsonException);
}

// ---------------------------------------------------------------------------
// Round-trip (serialize → parse)
// ---------------------------------------------------------------------------

TEST_CASE("Json: round-trip simple object") {
  JsonValuePtr original = Json::getValue("{\"name\":\"test\",\"value\":42}");
  std::string serialized = Json::writeValue(original);
  JsonValuePtr reparsed = Json::getValue(serialized);
  CHECK(reparsed->getType() == tinylib::kJsonTypeObj);
}

TEST_CASE("Json: round-trip simple array") {
  JsonValuePtr original = Json::getValue("[1,2,3]");
  std::string serialized = Json::writeValue(original);
  JsonValuePtr reparsed = Json::getValue(serialized);
  CHECK(reparsed->getType() == tinylib::kJsonTypeArray);
}

// ---------------------------------------------------------------------------
// Special characters in strings
// ---------------------------------------------------------------------------

TEST_CASE("Json: string with quote escape") {
  JsonValuePtr p = Json::getValue("\"say\\\"hi\\\"\"");
  CHECK(p->getType() == tinylib::kJsonTypeString);
}

TEST_CASE("Json: string with forward slash escape") {
  JsonValuePtr p = Json::getValue("\"path\\/to\\/file\"");
  CHECK(p->getType() == tinylib::kJsonTypeString);
}

TEST_CASE("Json: string with tab escape") {
  JsonValuePtr p = Json::getValue("\"col1\\tcol2\"");
  CHECK(p->getType() == tinylib::kJsonTypeString);
}

// ---------------------------------------------------------------------------
// Compatibility aliases
// ---------------------------------------------------------------------------

TEST_CASE("Json: Q_ compatibility aliases exist") {
  tinylib::Q_JsonValue* p1 = nullptr;
  tinylib::Q_JsonValueString* p2 = nullptr;
  tinylib::Q_JsonValueNum* p3 = nullptr;
  tinylib::Q_JsonValueObj* p4 = nullptr;
  tinylib::Q_JsonValueArray* p5 = nullptr;
  tinylib::Q_JsonValueBoolean* p6 = nullptr;
  tinylib::Q_Json* p7 = nullptr;
  (void)p1; (void)p2; (void)p3; (void)p4; (void)p5; (void)p6; (void)p7;
}
