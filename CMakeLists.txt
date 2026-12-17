cmake_minimum_required(VERSION 3.15)
project(cpplink VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(BUILD_TESTING "Enable building of tests" OFF)
option(CPPLINK_BUILD_PYTHON "Build the Python extension module" OFF)
# Arrow C++ is what reads and writes parquet, and nothing else: every column
# crosses into the core through the C Data Interface, whose structs are vendored.
# Off, the parquet entry points fail with the reason and the library links no
# Arrow, which is how the Python wheel is built -- its input and output are data
# frames. AUTO takes Arrow where find_package finds it, which is the conda
# environment, and does without it where it does not, which is a wheel build.
# The tests need parquet fixtures, so they need it on.
set(CPPLINK_WITH_ARROW AUTO CACHE STRING "Read and write parquet through Arrow C++: ON, OFF or AUTO")
set_property(CACHE CPPLINK_WITH_ARROW PROPERTY STRINGS AUTO ON OFF)

# Without this the default build has no -O flag at all, which costs roughly two
# orders of magnitude in the pair-evaluation loop. Debug builds must be asked for.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Sanitizers, as a comma-separated -fsanitize list ("address,undefined", "thread").
# Applied to every target so the tests and the CLI run instrumented; the presets
# in CMakePresets.json set it. Undefined behaviour aborts rather than being
# printed and recovered from, so a test that trips it fails.
set(CPPLINK_SANITIZE "" CACHE STRING
    "Sanitizers to build with: a comma-separated -fsanitize= list, empty for none")
if(CPPLINK_SANITIZE)
    add_compile_options(-fsanitize=${CPPLINK_SANITIZE} -fno-omit-frame-pointer)
    add_link_options(-fsanitize=${CPPLINK_SANITIZE})
    if(CPPLINK_SANITIZE MATCHES "undefined")
        add_compile_options(-fno-sanitize-recover=undefined)
    endif()
endif()

# nlohmann_json is header-only: the environment's where it has one, else the
# pinned release, fetched, which is what a wheel build on a bare runner does.
find_package(nlohmann_json QUIET)
if(NOT nlohmann_json_FOUND)
    include(FetchContent)
    set(JSON_BuildTests OFF CACHE INTERNAL "")
    FetchContent_Declare(nlohmann_json
        URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
        URL_HASH SHA256=42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa)
    FetchContent_MakeAvailable(nlohmann_json)
    message(STATUS "nlohmann_json: fetched v3.12.0")
endif()

if(CPPLINK_WITH_ARROW STREQUAL "AUTO")
    find_package(Arrow QUIET)
    find_package(Parquet QUIET)
    if(Arrow_FOUND AND Parquet_FOUND)
        set(CPPLINK_WITH_ARROW ON)
    else()
        set(CPPLINK_WITH_ARROW OFF)
    endif()
    message(STATUS "Arrow: ${CPPLINK_WITH_ARROW} (found automatically)")
elseif(CPPLINK_WITH_ARROW)
    find_package(Arrow REQUIRED)
    find_package(Parquet REQUIRED)
endif()

# Core logic lives in a library so both the CLI and the tests can link against it.
file(GLOB_RECURSE CPPLINK_SOURCES CONFIGURE_DEPENDS src/cpplink/*.cpp src/cpplink/*.hpp)
# `parquet_io.hpp` has two implementations and a build compiles one of them.
if(CPPLINK_WITH_ARROW)
    list(FILTER CPPLINK_SOURCES EXCLUDE REGEX "parquet_io_stub\\.cpp$")
else()
    list(FILTER CPPLINK_SOURCES EXCLUDE REGEX "parquet_io_arrow\\.cpp$")
endif()

# A GPU for `predict --gpu`: CUDA for an NVIDIA card, METAL for an Apple one. Off by
# default, so that no build needs a toolkit it did not ask for. Both compile the one
# kernel, gpu_kernel.hpp with gpu_score_kernel.hpp after it, when a run starts and from
# the text embedded here, so the build runs neither nvcc nor Xcode.
set(CPPLINK_GPU OFF CACHE STRING "GPU support for predict: CUDA, METAL or OFF")
set_property(CACHE CPPLINK_GPU PROPERTY STRINGS OFF CUDA METAL)
if(CPPLINK_GPU STREQUAL "CUDA")
    if(CMAKE_VERSION VERSION_LESS 3.17)
        message(FATAL_ERROR "CPPLINK_GPU=CUDA needs CMake 3.17, which finds the toolkit")
    endif()
    find_package(CUDAToolkit REQUIRED)
elseif(CPPLINK_GPU STREQUAL "METAL")
    enable_language(OBJCXX)
    set(CMAKE_OBJCXX_STANDARD 17)
    list(APPEND CPPLINK_SOURCES src/cpplink/gpu_metal.mm)
elseif(CPPLINK_GPU)
    message(FATAL_ERROR "CPPLINK_GPU is CUDA, METAL or OFF, not ${CPPLINK_GPU}")
endif()
if(CPPLINK_GPU)
    set(GPU_KERNEL_TEXT "")
    foreach(GPU_KERNEL gpu_kernel gpu_score_kernel)
        set(GPU_KERNEL ${CMAKE_CURRENT_SOURCE_DIR}/src/cpplink/${GPU_KERNEL}.hpp)
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${GPU_KERNEL})
        file(READ ${GPU_KERNEL} GPU_KERNEL_FILE)
        string(APPEND GPU_KERNEL_TEXT "${GPU_KERNEL_FILE}")
    endforeach()
    # In pieces: MSVC refuses a string literal past 16 KB and joins several, up to 64.
    string(LENGTH "${GPU_KERNEL_TEXT}" GPU_KERNEL_SIZE)
    set(GPU_KERNEL_PIECES "")
    set(GPU_KERNEL_AT 0)
    while(GPU_KERNEL_AT LESS GPU_KERNEL_SIZE)
        string(SUBSTRING "${GPU_KERNEL_TEXT}" ${GPU_KERNEL_AT} 12000 GPU_KERNEL_PIECE)
        string(APPEND GPU_KERNEL_PIECES "\nR\"kernel(${GPU_KERNEL_PIECE})kernel\"")
        math(EXPR GPU_KERNEL_AT "${GPU_KERNEL_AT} + 12000")
    endwhile()
    file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/generated/cpplink/gpu_kernel_text.hpp
         "#pragma once\nconstexpr char kGpuKernelText[] =${GPU_KERNEL_PIECES};\n")
endif()

add_library(cpplink_core ${CPPLINK_SOURCES})
if(CPPLINK_GPU)
    target_compile_definitions(cpplink_core PRIVATE CPPLINK_GPU_${CPPLINK_GPU})
    target_include_directories(cpplink_core PRIVATE
        ${CMAKE_CURRENT_BINARY_DIR}/generated)
endif()
if(CPPLINK_GPU STREQUAL "CUDA")
    target_link_libraries(cpplink_core PRIVATE CUDA::cuda_driver CUDA::nvrtc)
elseif(CPPLINK_GPU STREQUAL "METAL")
    set_source_files_properties(src/cpplink/gpu_metal.mm PROPERTIES
        COMPILE_OPTIONS "-fobjc-arc")
    target_link_libraries(cpplink_core PRIVATE "-framework Metal" "-framework Foundation")
endif()
target_include_directories(cpplink_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
# The Python extension is a shared module linking this static library, so its
# objects must be relocatable.
set_target_properties(cpplink_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(cpplink_core PUBLIC nlohmann_json::nlohmann_json)
if(CPPLINK_WITH_ARROW)
    target_link_libraries(cpplink_core PUBLIC Arrow::arrow_shared Parquet::parquet_shared)
endif()

add_executable(cpplink src/main.cpp)
target_link_libraries(cpplink PRIVATE cpplink_core)

if(CPPLINK_BUILD_PYTHON)
    add_subdirectory(python)
endif()

if(BUILD_TESTING)
    if(NOT CPPLINK_WITH_ARROW)
        message(FATAL_ERROR "the tests write parquet fixtures: BUILD_TESTING needs CPPLINK_WITH_ARROW=ON")
    endif()
    enable_testing()

    find_package(GTest REQUIRED)
    include(GoogleTest)

    file(GLOB TEST_SOURCES CONFIGURE_DEPENDS tests/*.cpp)
    # The target is cpplink_tests and the binary is run_tests: enable_testing()
    # defines a target called RUN_TESTS, and the Visual Studio generator names a
    # project file after its target, so a target called run_tests and that one
    # are the same file on a case-insensitive filesystem. Whichever is written
    # second wins, and building the test executable then runs ctest against a
    # tree with no test executable in it.
    add_executable(cpplink_tests ${TEST_SOURCES})
    set_target_properties(cpplink_tests PROPERTIES OUTPUT_NAME run_tests)
    target_link_libraries(cpplink_tests PRIVATE cpplink_core GTest::gtest_main)
    # Test-only headers are included as "tests/x.hpp", rooted at the project
    # directory, the way the library's are rooted at src/.
    target_include_directories(cpplink_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    # A test reading a checked-in fixture names it from the source tree, so the
    # suite passes from ctest's working directory as well as from the root.
    target_compile_definitions(cpplink_tests PRIVATE
        CPPLINK_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")

    # Arrow pulls in a large shared library graph; discovery needs longer than the
    # 5 s default to load it.
    gtest_discover_tests(cpplink_tests DISCOVERY_TIMEOUT 120)
endif()

# clang-tidy, run by the compiler driver on every translation unit it builds, with
# the checks in .clang-tidy. Set on the project's own targets rather than through
# CMAKE_CXX_CLANG_TIDY, so a fetched dependency is never checked. The tidy preset
# turns it on; it slows every compile, so it is off by default.
option(CPPLINK_CLANG_TIDY "Run clang-tidy on the project's sources while building" OFF)
if(CPPLINK_CLANG_TIDY)
    find_program(CLANG_TIDY_BIN clang-tidy REQUIRED)
    set(CLANG_TIDY_COMMAND "${CLANG_TIDY_BIN}")
    # The environment's clang-tidy ships without clang's builtin headers, so a
    # system header reaching <stdarg.h> is a fatal error, and on a half-parsed
    # file every check reads nonsense: a string passed to three calls is reported
    # unused. The compiler that builds the tree has them, so point there.
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        execute_process(
            COMMAND ${CMAKE_CXX_COMPILER} -print-resource-dir
            OUTPUT_VARIABLE CLANG_RESOURCE_DIR
            OUTPUT_STRIP_TRAILING_WHITESPACE)
        list(APPEND CLANG_TIDY_COMMAND "--extra-arg=-resource-dir=${CLANG_RESOURCE_DIR}")
    endif()
    foreach(tidy_target cpplink_core cpplink cpplink_tests)
        if(TARGET ${tidy_target})
            set_target_properties(${tidy_target} PROPERTIES
                CXX_CLANG_TIDY "${CLANG_TIDY_COMMAND}")
        endif()
    endforeach()
endif()

# clang-format target
find_program(CLANG_FORMAT_BIN clang-format)
file(GLOB PYTHON_BINDING_SOURCES CONFIGURE_DEPENDS python/bindings/*.cpp
     python/bindings/*.hpp)

if(CLANG_FORMAT_BIN)
    add_custom_target(
        format
        COMMAND ${CLANG_FORMAT_BIN} -i ${CPPLINK_SOURCES} src/main.cpp ${TEST_SOURCES}
                ${PYTHON_BINDING_SOURCES}
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        COMMENT "Running clang-format on source files"
    )
else()
    message(WARNING "clang-format not found")
endif()

install(TARGETS cpplink RUNTIME DESTINATION bin)
