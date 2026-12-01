cmake_minimum_required(VERSION 3.10)
project(distributed_mmio LANGUAGES C CXX)

option(DMMIO_ENABLE_MPI "Enable MPI for distributed reading" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)


### CCUTILS dependency ###
set(CCUTILS_ENABLE_MPI  ON  CACHE BOOL "")
include(FetchContent)
FetchContent_Declare(
    ccutils
    GIT_REPOSITORY https://github.com/ThomasPasquali/ccutils.git
    # Pinned so that upstream changes cannot silently break the build
    GIT_TAG        abb6fedd535e4c34f61baf8d449927a9fc1d5d2d
)
FetchContent_MakeAvailable(ccutils)

### Distributed MMIO library ###
add_library(dmmio STATIC 
    ${CMAKE_CURRENT_SOURCE_DIR}/src/mmio/mmio.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/mmio/io.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/mmio/utils.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/c/wrapper.cpp)
target_include_directories(dmmio PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(dmmio PRIVATE ccutils::ccutils)

### MTX to BMTX converter ###
option(DMMIO_TOOLS "Build mtx_to_bmtx tool" OFF)
if(DMMIO_TOOLS)
    add_executable(mtx_to_bmtx ${CMAKE_CURRENT_SOURCE_DIR}/src/tools/mtx_to_bmtx.cpp)
    target_link_libraries(mtx_to_bmtx PRIVATE dmmio ccutils::ccutils)
endif()

# ---------------- MPI (Optional) ----------------
if(DMMIO_ENABLE_MPI)
    message("DMMIO: Enabling MPI module")
    find_package(MPI REQUIRED COMPONENTS C CXX)  # Provides MPI::MPI_C and MPI::MPI_CXX
    target_sources(dmmio PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dmmio/dmmio.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dmmio/dio.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dmmio/partitioning.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dmmio/dutils.cpp
    )
    target_link_libraries(dmmio PRIVATE MPI::MPI_C MPI::MPI_CXX ccutils::ccutils_mpi)
    if(DMMIO_TOOLS)
        target_link_libraries(mtx_to_bmtx PRIVATE MPI::MPI_C MPI::MPI_CXX ccutils::ccutils_mpi)
    endif()
endif()

# ---------------- Dynamic matrices (Optional) ----------------
option(DMMIO_ENABLE_DYNAMIC "Enable dynamic matrices (.mtxd/.bmtxd)" OFF)
if(DMMIO_ENABLE_DYNAMIC)
    message("DMMIO: Enabling dynamic module")
    target_sources(dmmio PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dynamic/dio.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dynamic/events.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dynamic/update.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dynamic/dynamic.cpp
    )
    if(DMMIO_ENABLE_MPI)
        target_sources(dmmio PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/dynamic/ddynamic.cpp)
    endif()
    if(DMMIO_TOOLS)
        add_executable(mtxd_to_bmtxd ${CMAKE_CURRENT_SOURCE_DIR}/src/tools/mtxd_to_bmtxd.cpp)
        target_link_libraries(mtxd_to_bmtxd PRIVATE dmmio)
        if(DMMIO_ENABLE_MPI)
            target_link_libraries(mtxd_to_bmtxd PRIVATE MPI::MPI_C MPI::MPI_CXX)
        endif()
    endif()
endif()