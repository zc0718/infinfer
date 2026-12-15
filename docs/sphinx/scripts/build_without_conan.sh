#!/bin/sh
# Build the library with a compiler and one -I flag; no Conan and no CMake.
set -eu
mkdir -p build
for f in $(find src -name '*.c' -o -name '*.cpp'); do
    case "$f" in
        *.c)   cc  -std=c11   -O2 -Iinclude -c "$f" -o "build/$(echo "$f" | tr / _).o" ;;
        *.cpp) c++ -std=c++17 -O2 -Iinclude -c "$f" -o "build/$(echo "$f" | tr / _).o" ;;
    esac
done
ar rcs build/libinfinfer.a build/*.o

# Use the archive from C (the runtime layer is C++, so a C consumer adds
# -lstdc++):
#   cc -std=c11 -Iinclude main.c build/libinfinfer.a -lm -lstdc++ -o my_app
# From C++ the driver already links libstdc++:
#   c++ -std=c++17 -Iinclude main.cpp build/libinfinfer.a -lm -o my_app
