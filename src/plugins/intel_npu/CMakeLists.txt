# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    cmake_minimum_required(VERSION 3.26)
    project(OpenVINOIntelNpuPlugin)
    find_package(OpenVINODeveloperPackage REQUIRED)
    if(NOT DEFINED ENABLE_INTEL_NPU)
        set(ENABLE_INTEL_NPU ON CACHE BOOL "Enable Intel NPU plugin" FORCE)
    endif()
    if(NOT DEFINED BUILD_SHARED_LIBS)
        set(BUILD_SHARED_LIBS ON CACHE BOOL "Build shared libraries" FORCE)
    endif()
    if(NOT DEFINED ENABLE_LTO)
        set(ENABLE_LTO OFF CACHE BOOL "Enable Link Time Optimization" FORCE)
    endif()
    ov_set_temp_directory(TEMP "${OpenVINO_SOURCE_DIR}")
    if(NOT DEFINED CMAKE_RUNTIME_OUTPUT_DIRECTORY)
        set(_ov_out_root "${OUTPUT_ROOT}")
        if("${_ov_out_root}" STREQUAL "")
            set(_ov_out_root "D:/ov_build/out")
        endif()
        set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${_ov_out_root}/bin/intel64/${CMAKE_BUILD_TYPE}")
        set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${_ov_out_root}/bin/intel64/${CMAKE_BUILD_TYPE}")
        set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
    endif()
    if(NOT COMMAND ov_developer_package_export_targets)
        function(ov_developer_package_export_targets)
        endfunction()
    endif()
    if(NOT TARGET openvino::zero_loader)
        add_subdirectory("${OpenVINO_SOURCE_DIR}/thirdparty/level_zero" level_zero_thirdparty EXCLUDE_FROM_ALL)
        if(TARGET ze_loader AND NOT TARGET LevelZero::LevelZero)
            add_library(LevelZero::LevelZero ALIAS ze_loader)
        endif()
        if(NOT TARGET LevelZero::Headers)
            add_library(level_zero_headers INTERFACE)
            add_library(LevelZero::Headers ALIAS level_zero_headers)
            if(TARGET prepare_ze_headers)
                add_dependencies(level_zero_headers prepare_ze_headers)
            endif()
            get_target_property(ZE_INCLUDE_DIRS LevelZero::LevelZero INTERFACE_INCLUDE_DIRECTORIES)
            target_include_directories(level_zero_headers INTERFACE ${ZE_INCLUDE_DIRS})
        endif()
        add_subdirectory("${OpenVINO_SOURCE_DIR}/src/common/zero_loader" zero_loader_common EXCLUDE_FROM_ALL)
        if(TARGET openvino_zero_loader AND NOT TARGET openvino::zero_loader)
            add_library(openvino::zero_loader ALIAS openvino_zero_loader)
        endif()
    endif()
endif()

if (NOT ENABLE_INTEL_NPU)
    return()
endif()

#
# Build properties
#

set(NPU_DEVICE_NAME "NPU")
string(TOLOWER "${NPU_DEVICE_NAME}" NPU_PLUGIN_COMPONENT)
set(NPU_INTERNAL_COMPONENT "${NPU_PLUGIN_COMPONENT}_internal")

set(NPU_PLUGIN_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR})

include(cmake/features.cmake)

if(ENABLE_INTEL_NPU_COMPILER)
    if(BUILD_SHARED_LIBS)
        include(cmake/download_compiler_libs.cmake)
    else()
        message(FATAL_ERROR "Intel NPU Compiler library is not available when BUILD_SHARED_LIBS is OFF!")
    endif()
else()
    message(STATUS "The download of Intel NPU Compiler library is skipped!")
endif()

# to allow overriding CMAKE_CXX_STANDARD from the command line (e.g. the C++20 opt-in CI jobs)
if(NOT DEFINED CMAKE_CXX_STANDARD)
    set(CMAKE_CXX_STANDARD 17)
endif()

if(ENABLE_NPU_DEBUG_CAPS)
    add_compile_definitions(NPU_PLUGIN_DEVELOPER_BUILD)
endif()

add_subdirectory(thirdparty EXCLUDE_FROM_ALL)

#
# Warnings as errors
#

macro(remove_compiler_flags FLAGS)
    string(REPLACE " " ";" _tokened_list "${FLAGS}")
    foreach(flag IN LISTS _tokened_list)
        string(REPLACE "${flag}" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
        string(REPLACE "${flag}" "" CMAKE_C_FLAGS "${CMAKE_C_FLAGS}")
        string(REPLACE "${flag}" "" CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE}")
        string(REPLACE "${flag}" "" CMAKE_C_FLAGS_RELEASE "${CMAKE_C_FLAGS_RELEASE}")
    endforeach()
endmacro()

if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    set(CMAKE_COMPILE_WARNING_AS_ERROR ON)
    remove_compiler_flags(/wd4996)
    if(CMAKE_VERSION VERSION_LESS 3.24)
        ov_add_compiler_flags(/WX)
    endif()

    set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} /WX")
    set(CMAKE_MODULE_LINKER_FLAGS "${CMAKE_MODULE_LINKER_FLAGS} /WX")
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} /WX")
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    ov_add_compiler_flags(-fno-gnu-unique)
    # Disable -Warray-bounds for GCC 15 and later due to false positive in the compiler.
    if (CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 15.0)
        ov_add_compiler_flags(-Wno-array-bounds)
    endif()
endif()

if(CMAKE_COMPILE_WARNING_AS_ERROR)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID STREQUAL "Clang" OR CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        remove_compiler_flags(-Wno-error=deprecated-declarations)
        ov_add_compiler_flags(-Werror)

    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "Intel")
        if(WIN32)
            remove_compiler_flags(/Qdiag-disable:1478,1786)
        else()
            remove_compiler_flags(-diag-disable=1478,1786)
        endif()
    endif()
endif()

add_subdirectory(src)

if(ENABLE_TESTS)
    add_subdirectory(tests)
endif()

if(ENABLE_INTEL_NPU_INTERNAL)
    add_subdirectory(tools)

    ov_cpack_add_component(${NPU_INTERNAL_COMPONENT} HIDDEN)
endif()
