cmake_minimum_required(VERSION 3.16)
project(pdc_convolution CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Optimised build by default; timing a Debug build is meaningless.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

find_package(OpenMP REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs highgui)

# Core library shared by the test, the benchmark and the GUI.
add_library(convlib STATIC src/convolution.cpp)
target_include_directories(convlib PUBLIC include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(convlib PUBLIC OpenMP::OpenMP_CXX ${OpenCV_LIBS})

if(MSVC)
  # MSVC's default /openmp is OpenMP 2.0, which lacks collapse() and omp_set_schedule().
  # /openmp:llvm (Visual Studio 2019 16.9+) supports what this project uses.
  target_compile_options(convlib PUBLIC /openmp:llvm)
else()
  # No -ffast-math on purpose: it lets the compiler reorder float sums, which would
  # make parallel and sequential results differ in the last bits.
  target_compile_options(convlib PRIVATE -Wall -Wextra)
endif()

add_executable(test_correctness src/test_correctness.cpp)
target_link_libraries(test_correctness PRIVATE convlib)

add_executable(benchmark src/benchmark.cpp)
target_link_libraries(benchmark PRIVATE convlib)

# Demo window with sliders. highgui (windows and trackbars) comes in through OpenCV_LIBS.
add_executable(gui src/gui.cpp)
target_link_libraries(gui PRIVATE convlib)
