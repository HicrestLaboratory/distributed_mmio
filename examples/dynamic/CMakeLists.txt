cmake_minimum_required(VERSION 3.18)
project(DMMIO_Dynamic_Example LANGUAGES C CXX)

set(DMMIO_ENABLE_DYNAMIC ON CACHE BOOL "")
set(DMMIO_TOOLS          ON CACHE BOOL "")
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../.. distributed_mmio)

add_executable(main main.cpp)
target_link_libraries(main PRIVATE dmmio)
