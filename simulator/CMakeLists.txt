cmake_minimum_required(VERSION 3.13.0)

project(taurabots)

enable_testing()

set(CMAKE_MODULE_PATH "${CMAKE_SOURCE_DIR}/cmake")
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(POLICY CMP0071)
    cmake_policy(SET CMP0071 NEW)
endif()

if(POLICY CMP0072)
    cmake_policy(SET CMP0072 NEW)
endif()

if(POLICY CMP0114)
    cmake_policy(SET CMP0114 OLD)
endif()

if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

include(CheckCXXCompilerFlag)

CHECK_CXX_COMPILER_FLAG(-std=c++20 HAVE_CPP20)

if(NOT HAVE_CPP20)
    message(FATAL_ERROR
        "Your compiler does not understand -std=c++20, consider updating your compiler"
    )
endif()

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall")
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED YES)
set(CMAKE_CXX_EXTENSIONS ON)

if(NOT CMAKE_BUILD_TYPE)
    message(STATUS "Setting build type to Release")
    set(CMAKE_BUILD_TYPE "Release")
endif()

if(NOT DEFINED CMAKE_TOOLCHAIN_FILE)
    message(STATUS "No toolchain file specified, using system compiler")
    set(CMAKE_TOOLCHAIN_FILE)
endif()

option(BUILD_PYTHON_BINDINGS "Build the erforce_sim python module (RL environments)" OFF)
if(BUILD_PYTHON_BINDINGS)
    # static libs (incl. bullet/protobuf) end up in a shared python module
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

add_custom_target(download)

include(EnvHelper)

find_package(OpenGL REQUIRED)

set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

set(DEPENDENCY_DOWNLOADS "${CMAKE_BINARY_DIR}/dependencies")
set(LOCAL_DEPENDENCY_ARCHIVES "${CMAKE_SOURCE_DIR}/dependencies")

include(BuildProtobuf)
include(BuildBullet)
include(BuildEigen)

set(CMAKE_AUTOMOC ON)

find_package(
    Qt6
    COMPONENTS Core Widgets OpenGLWidgets Network OpenGL Gui
    REQUIRED
)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_subdirectory(src)
