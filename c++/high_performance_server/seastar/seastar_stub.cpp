// Stub for platforms where seastar is not available.
// Build with --config=with_seastar to use the real seastar implementation.

#include <iostream>

int main() {
    std::cerr << "seastar echo server is disabled on this platform." << std::endl;
    std::cerr << "Rebuild with --config=with_seastar to enable." << std::endl;
    return 0;
}
