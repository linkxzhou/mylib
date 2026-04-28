#include "tinylib_mmap.h"
#include <iostream>
#include <cstring>

int main() {
    const char* file_path = "test_sync.dat";
    size_t size = 1024;

    try {
        tinylib::Mmap mmap_obj;
        mmap_obj.mmap(file_path, size);

        if (mmap_obj.IsCreate()) {
            std::cout << "File created.\n";
        }

        char* ptr = static_cast<char*>(mmap_obj.GetPointer());
        std::strcpy(ptr, "Hello, tinylib mmap!");
        
        mmap_obj.msync(true); // 同步到磁盘
        std::cout << "Data synced to file.\n";

    } catch (const tinylib::MmapException& e) {
        std::cerr << "Mmap error: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
