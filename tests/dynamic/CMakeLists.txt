cmake_minimum_required(VERSION 3.18)
project(Distributed_MMIO_Dynamic_Tests LANGUAGES C CXX)

find_package(MPI REQUIRED COMPONENTS C CXX)

set(DMMIO_ENABLE_MPI     ON CACHE BOOL "")
set(DMMIO_ENABLE_DYNAMIC ON CACHE BOOL "")
set(DMMIO_TOOLS          ON CACHE BOOL "")
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../.. distributed_mmio)

add_executable(test_dynamic test_dynamic.cpp)
target_link_libraries(test_dynamic PRIVATE dmmio MPI::MPI_CXX)

add_executable(test_ddynamic test_ddynamic.cpp)
target_link_libraries(test_ddynamic PRIVATE dmmio MPI::MPI_CXX)
