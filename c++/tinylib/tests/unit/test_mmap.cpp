// tests/unit/test_mmap.cpp
// Unit tests for q_mmap.h — Mmap (memory-mapped file).
#include "doctest.h"
#include "tinylib_mmap.h"
#include <cstdio>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

using tinylib::Mmap;
using tinylib::MmapException;

TEST_CASE("Mmap: mmap from file creates new file") {
  char tmpfile[] = "/tmp/tinylib_test_mmap_XXXXXX";
  int fd = mkstemp(tmpfile);
  REQUIRE(fd >= 0);
  close(fd);
  // Delete the file so mmap will create it
  unlink(tmpfile);

  Mmap mm;
  REQUIRE_NOTHROW(mm.mmap(tmpfile, 4096));
  CHECK(mm.IsCreate() == true);
  CHECK(mm.GetPointer() != nullptr);
  CHECK(mm.GetSize() == 4096);

  mm.munmap();
  unlink(tmpfile);
}

TEST_CASE("Mmap: write to mapped memory and msync") {
  char tmpfile[] = "/tmp/tinylib_test_mmap_write_XXXXXX";
  int fd = mkstemp(tmpfile);
  REQUIRE(fd >= 0);
  close(fd);
  unlink(tmpfile);

  Mmap mm;
  mm.mmap(tmpfile, 4096);
  REQUIRE(mm.GetPointer() != nullptr);

  // Write some data
  char* p = static_cast<char*>(mm.GetPointer());
  memcpy(p, "test_data", 9);

  // Sync to disk
  REQUIRE_NOTHROW(mm.msync(true));

  mm.munmap();
  unlink(tmpfile);
}

TEST_CASE("Mmap: mmap existing file sets IsCreate false") {
  char tmpfile[] = "/tmp/tinylib_test_mmap_exist_XXXXXX";
  int fd = mkstemp(tmpfile);
  REQUIRE(fd >= 0);
  // Write some data so the file exists with proper size
  write(fd, "0", 1);
  close(fd);

  Mmap mm;
  REQUIRE_NOTHROW(mm.mmap(tmpfile, 4096));
  CHECK(mm.IsCreate() == false);
  CHECK(mm.GetPointer() != nullptr);

  mm.munmap();
  unlink(tmpfile);
}

TEST_CASE("Mmap: SetOwner(false) prevents munmap on destruction") {
  char tmpfile[] = "/tmp/tinylib_test_mmap_owner_XXXXXX";
  int fd = mkstemp(tmpfile);
  REQUIRE(fd >= 0);
  close(fd);
  unlink(tmpfile);

  {
    Mmap mm(false);  // Not owner
    mm.mmap(tmpfile, 4096);
    void* ptr = mm.GetPointer();
    CHECK(ptr != nullptr);
    // Destructor should NOT call munmap since is_owner_ = false
  }

  // Verify the mapping is still accessible would require another process,
  // so we just ensure no crash occurred.
  unlink(tmpfile);
}

TEST_CASE("Mmap: munmap on empty object is safe") {
  Mmap mm;
  REQUIRE_NOTHROW(mm.munmap());
  CHECK(mm.GetPointer() == nullptr);
  CHECK(mm.GetSize() == 0);
}

TEST_CASE("Mmap: double munmap is safe") {
  char tmpfile[] = "/tmp/tinylib_test_mmap_double_XXXXXX";
  int fd = mkstemp(tmpfile);
  REQUIRE(fd >= 0);
  close(fd);
  unlink(tmpfile);

  Mmap mm;
  mm.mmap(tmpfile, 4096);
  mm.munmap();
  REQUIRE_NOTHROW(mm.munmap());  // Second munmap should be safe

  unlink(tmpfile);
}

TEST_CASE("Mmap: GetSize returns mapped length") {
  char tmpfile[] = "/tmp/tinylib_test_mmap_size_XXXXXX";
  int fd = mkstemp(tmpfile);
  REQUIRE(fd >= 0);
  close(fd);
  unlink(tmpfile);

  Mmap mm;
  mm.mmap(tmpfile, 8192);
  CHECK(mm.GetSize() == 8192);

  mm.munmap();
  unlink(tmpfile);
}

TEST_CASE("Q_MMap / Q_Mmap alias compiles") {
  tinylib::Q_MMap mm1;
  tinylib::Q_Mmap mm2;
  (void)mm1;
  (void)mm2;
}
