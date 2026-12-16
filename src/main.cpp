// Copyright 2026 Mathieu Fourment
// SPDX-License-Identifier: MIT

#include <cstdio>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

#include "cpplink/app.hpp"

int main(int argc, char* argv[]) {
    try {
        const std::vector<std::string> args(argv + 1, argv + argc);
        return cpplink::Run(args, std::cout, std::cerr);
    } catch (const std::exception& failure) {
        std::fprintf(stderr, "cpplink: %s\n", failure.what());
        return 1;
    }
}
