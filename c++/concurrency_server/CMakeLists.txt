cmake_minimum_required(VERSION 3.10)
project(ConcurrencyServer CXX)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_compile_options(-Wall -Wextra -Wpedantic -pthread)

include_directories(. base servers)

add_executable(server 
    main.cpp 
    base/event_dispatcher.cpp 
    base/coroutine.cpp
)

target_link_libraries(server pthread)
