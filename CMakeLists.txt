cmake_minimum_required(VERSION 3.16)
project(focaldma LANGUAGES CXX)

include(CTest)

add_library(focaldma src/focaldma.cpp)
target_include_directories(focaldma PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(focaldma PUBLIC cxx_std_17)
target_compile_options(focaldma PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(focaldma PRIVATE ${CMAKE_DL_LIBS})

if(BUILD_TESTING)
    add_executable(focaldma_alignment_test tests/alignment_test.cpp)
    target_link_libraries(focaldma_alignment_test PRIVATE focaldma)
    add_test(NAME focaldma_alignment COMMAND focaldma_alignment_test)
endif()
