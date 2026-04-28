// tests/unit/test_file.cpp
// Unit tests for tc_file.h — File operations utility class.
#include "doctest.h"
#include "tinylib_file.h"

#include <string>
#include <unistd.h>

using tinylib::File;
using tinylib::FileException;

// ---------------------------------------------------------------------------
// FileException
// ---------------------------------------------------------------------------

TEST_CASE("FileException: construction with message") {
  FileException ex("file error");
  CHECK(std::string(ex.what()).find("file error") != std::string::npos);
}

TEST_CASE("FileException: construction with message and error code") {
  FileException ex("file error", 42);
  CHECK(std::string(ex.what()).find("file error") != std::string::npos);
}

TEST_CASE("FileException: is derived from Exception") {
  FileException ex("test");
  tinylib::Exception* base = &ex;
  (void)base;
}

// ---------------------------------------------------------------------------
// ExtractFilePath
// ---------------------------------------------------------------------------

TEST_CASE("File: ExtractFilePath returns directory portion") {
  std::string path = File::ExtractFilePath("/var/log/test.log");
  CHECK(path == "/var/log/");
}

TEST_CASE("File: ExtractFilePath with no directory returns current dir") {
  std::string path = File::ExtractFilePath("filename.txt");
  CHECK(path == "./");
}

TEST_CASE("File: ExtractFilePath with trailing slash") {
  std::string path = File::ExtractFilePath("/var/log/");
  CHECK(path == "/var/log/");
}

// ---------------------------------------------------------------------------
// ExtractFileName
// ---------------------------------------------------------------------------

TEST_CASE("File: ExtractFileName returns file name portion") {
  std::string name = File::ExtractFileName("/var/log/test.log");
  CHECK(name == "test.log");
}

TEST_CASE("File: ExtractFileName with no directory returns original") {
  std::string name = File::ExtractFileName("filename.txt");
  CHECK(name == "filename.txt");
}

// ---------------------------------------------------------------------------
// ExtractFileExt
// ---------------------------------------------------------------------------

TEST_CASE("File: ExtractFileExt returns extension") {
  std::string ext = File::ExtractFileExt("test.log");
  CHECK(ext == "log");
}

TEST_CASE("File: ExtractFileExt with no extension returns empty") {
  std::string ext = File::ExtractFileExt("filename");
  CHECK(ext == "");
}

TEST_CASE("File: ExtractFileExt with multiple dots") {
  std::string ext = File::ExtractFileExt("archive.tar.gz");
  CHECK(ext == "gz");
}

// ---------------------------------------------------------------------------
// ExcludeFileExt
// ---------------------------------------------------------------------------

TEST_CASE("File: ExcludeFileExt removes extension") {
  std::string result = File::ExcludeFileExt("test.log");
  CHECK(result == "test");
}

TEST_CASE("File: ExcludeFileExt with path") {
  std::string result = File::ExcludeFileExt("/var/log/test.log");
  CHECK(result == "/var/log/test");
}

// ---------------------------------------------------------------------------
// File existence
// ---------------------------------------------------------------------------

TEST_CASE("File: IsFileExist returns false for nonexistent file") {
  CHECK(File::IsFileExist("/nonexistent/path/to/file.txt") == false);
}

TEST_CASE("File: IsFileExist returns true for existing directory") {
  CHECK(File::IsFileExistEx("/tmp", S_IFDIR) == true);
}

// ---------------------------------------------------------------------------
// IsAbsolute
// ---------------------------------------------------------------------------

TEST_CASE("File: IsAbsolute returns true for absolute path") {
  CHECK(File::IsAbsolute("/var/log/test.log") == true);
}

TEST_CASE("File: IsAbsolute returns false for relative path") {
  CHECK(File::IsAbsolute("relative/path") == false);
}

// ---------------------------------------------------------------------------
// SimplifyDirectory
// ---------------------------------------------------------------------------

TEST_CASE("File: SimplifyDirectory removes trailing slash") {
  std::string result = File::SimplifyDirectory("/var/log/");
  CHECK(result == "/var/log");
}

TEST_CASE("File: SimplifyDirectory keeps path without trailing slash") {
  std::string result = File::SimplifyDirectory("/var/log");
  CHECK(result == "/var/log");
}

// ---------------------------------------------------------------------------
// Directory operations
// ---------------------------------------------------------------------------

TEST_CASE("File: MakeDirRecursive creates directory chain") {
  std::string dir = "/tmp/tinylib_test_dir_" + std::to_string(getpid());
  bool result = File::MakeDirRecursive(dir);
  CHECK(result == true);
  CHECK(File::IsFileExist(dir, S_IFDIR) == true);
  // Clean up
  rmdir(dir.c_str());
}

// ---------------------------------------------------------------------------
// LoadToString / SaveToFile round-trip
// ---------------------------------------------------------------------------

TEST_CASE("File: SaveToFile then LoadToString round-trip") {
  std::string dir = "/tmp/tinylib_test_" + std::to_string(getpid());
  File::MakeDirRecursive(dir);
  std::string filepath = dir + "/test_io.txt";
  std::string content = "Hello, tinylib File!";

  File::SaveToFile(filepath, content);
  std::string loaded = File::LoadToString(filepath);
  CHECK(loaded == content);

  // Clean up
  File::RemoveFile(filepath, false);
  rmdir(dir.c_str());
}
