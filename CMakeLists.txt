cmake_minimum_required(VERSION 3.20)
project(cs6420_project)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include_directories(include)

# OpenCV: used only for basic image operations (reading images, box filter,
# Sobel, morphology). The max-flow / min-cut
# algorithms (alg_maxflow.cpp) are written from scratch.
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)

FILE(GLOB ALG_CPP src/alg_*.cpp)
add_executable(prog1 src/part1.cpp ${ALG_CPP})

Include(FetchContent)

FetchContent_Declare(
  Catch2
  GIT_REPOSITORY https://github.com/catchorg/Catch2.git
  GIT_TAG        v3.8.1 # or a later release
)

FetchContent_MakeAvailable(Catch2)

add_executable(tester1 test/tester1.cpp ${ALG_CPP})
target_link_libraries(tester1 PRIVATE Catch2::Catch2WithMain)

add_executable(tester2 test/tester2.cpp ${ALG_CPP})
target_link_libraries(tester2 PRIVATE Catch2::Catch2WithMain)

# Every target shares the alg_*.cpp sources, so every target needs OpenCV.
foreach(target prog1 tester1 tester2)
  target_link_libraries(${target} PRIVATE ${OpenCV_LIBS})
  if(NOT MSVC)
    # OpenCV 4.6's own headers trigger this warning under C++20.
    target_compile_options(${target} PRIVATE -Wno-deprecated-enum-enum-conversion)
  endif()
endforeach()

# So `make tester` (as documented in the README) builds both testers at once.
add_custom_target(tester DEPENDS tester1 tester2)

enable_testing()
add_test(NAME max_flow COMMAND tester1)
add_test(NAME segmentation COMMAND tester2)
