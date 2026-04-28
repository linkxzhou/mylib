// tests/unit/test_des.cpp
// Unit tests for tc_des.h — DES/3DES encryption and decryption.
#include "doctest.h"
#include "tinylib_des.h"

#include <string>

using tinylib::Des;
using tinylib::DesException;

// ---------------------------------------------------------------------------
// DES encrypt/decrypt round-trip
// ---------------------------------------------------------------------------

TEST_CASE("Des: DES encrypt then decrypt returns original data") {
  const char* key = "12345678";  // 8-byte key
  std::string plaintext = "Hello, DES!";
  std::string encrypted = Des::Encrypt(key, plaintext.c_str(), plaintext.size());
  CHECK(encrypted.empty() == false);
  CHECK(encrypted.size() > 0);

  std::string decrypted = Des::Decrypt(key, encrypted.c_str(), encrypted.size());
  CHECK(decrypted == plaintext);
}

TEST_CASE("Des: DES encrypt with short key (padded with 0x00)") {
  const char* key = "key";  // < 8 bytes, will be padded
  std::string plaintext = "test data";
  std::string encrypted = Des::Encrypt(key, plaintext.c_str(), plaintext.size());
  CHECK(encrypted.empty() == false);

  std::string decrypted = Des::Decrypt(key, encrypted.c_str(), encrypted.size());
  CHECK(decrypted == plaintext);
}

// ---------------------------------------------------------------------------
// 3DES encrypt/decrypt round-trip
// ---------------------------------------------------------------------------

TEST_CASE("Des: 3DES encrypt then decrypt returns original data") {
  const char* key = "123456789012345678901234";  // 24-byte key
  std::string plaintext = "Hello, 3DES!";
  std::string encrypted = Des::Encrypt3(key, plaintext.c_str(), plaintext.size());
  CHECK(encrypted.empty() == false);

  std::string decrypted = Des::Decrypt3(key, encrypted.c_str(), encrypted.size());
  CHECK(decrypted == plaintext);
}

// ---------------------------------------------------------------------------
// DES padding
// ---------------------------------------------------------------------------

TEST_CASE("Des: DES encrypted data length is multiple of 8") {
  const char* key = "12345678";
  std::string plaintext = "12345";  // 5 bytes → padded to 8 bytes → encrypted to 8 bytes
  // Should pad 8 extra bytes (0x08 repeated) and encrypt
  std::string encrypted = Des::Encrypt(key, plaintext.c_str(), plaintext.size());
  CHECK(encrypted.size() % 8 == 0);

  std::string decrypted = Des::Decrypt(key, encrypted.c_str(), encrypted.size());
  CHECK(decrypted == plaintext);
}

TEST_CASE("Des: 3DES encrypted data length is multiple of 8") {
  const char* key = "123456789012345678901234";
  std::string plaintext = "12345";  // 5 bytes, already multiple of 8? No, need padding
  // Should pad 8 extra bytes (0x08 repeated) and encrypt
  std::string encrypted = Des::Encrypt3(key, plaintext.c_str(), plaintext.size());
  CHECK(encrypted.size() % 8 == 0);  // 16 + 8 padding = 24

  std::string decrypted = Des::Decrypt3(key, encrypted.c_str(), encrypted.size());
  CHECK(decrypted == plaintext);
}

// ---------------------------------------------------------------------------
// Empty data
// ---------------------------------------------------------------------------

TEST_CASE("Des: DES encrypt empty string returns padded data") {
  const char* key = "12345678";
  std::string encrypted = Des::Encrypt(key, "", 0);
  // Empty input gets padded with 0x08 x8 (8 bytes), then encrypted
  CHECK(encrypted.empty() == false);
  CHECK(encrypted.size() % 8 == 0);
}

TEST_CASE("Des: 3DES encrypt empty string returns padded data") {
  const char* key = "123456789012345678901234";
  std::string encrypted = Des::Encrypt3(key, "", 0);
  // Empty input gets padded with 0x08 x8 (8 bytes), then encrypted
  CHECK(encrypted.empty() == false);
  CHECK(encrypted.size() % 8 == 0);
}
