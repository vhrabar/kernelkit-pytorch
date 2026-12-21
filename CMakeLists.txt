cmake_minimum_required(VERSION 3.27)
set(CMAKE_OSX_DEPLOYMENT_TARGET "14.0" CACHE STRING "Minimum macOS version")
project(KernelKit NONE)
add_subdirectory(packages/kernelkit-pytorch)
