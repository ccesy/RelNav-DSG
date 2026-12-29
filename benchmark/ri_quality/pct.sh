#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source env.sh
build="$nav/.runtime/r5/build/topo_planner_exec"
read -ra flags <<< "$(sed -n 's/^CXX_INCLUDES = //p' "$build/CMakeFiles/pct_tomogram_test.dir/flags.make")"
g++ -std=c++17 -O2 -DNDEBUG "${flags[@]}" probe_pct.cpp -L"$build" -lplaces_astar_core -Wl,-rpath,"$build" -o "$1/probe_pct"
