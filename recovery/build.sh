#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
check_space
if [[ ! -d .local/source ]]; then
    mkdir .local/source
    revision=$(python3 -c "import json;print(json.load(open('recovery/freeze.json'))['gitlinks']['open_vins'])")
    git -C "${RELNAV_OPEN_VINS_REPO:-../RelNav-DSG/src/third_party/open_vins}" archive "$revision" ov_core ov_init ov_msckf |
        tar -x -C .local/source
    git apply --no-index --directory=.local/source recovery/patches/open_vins.patch
fi
python3 recovery/verify.py
# ROS2.cmake installs an upstream example config directory. The run uses only recovery/config.
mkdir -p .local/source/config
prefix="$local_root/install"
export CMAKE_PREFIX_PATH="$prefix:$CMAKE_PREFIX_PATH"
export AMENT_PREFIX_PATH="$prefix:$AMENT_PREFIX_PATH"
export LD_LIBRARY_PATH="$prefix/lib:$LD_LIBRARY_PATH"
for pkg in ov_core ov_init ov_msckf; do
    check_space
    echo "$(date -Iseconds) $pkg"
    build="$local_root/build/$pkg"
    {
        cmake -S ".local/source/$pkg" -B "$build" -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG -g0" -DCMAKE_INSTALL_PREFIX="$prefix" \
            -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DBUILD_TESTING=OFF
        cmake --build "$build" --parallel 2
        cmake --install "$build"
    } > ".local/log/$pkg.log" 2>&1
done
sha256sum .local/install/lib/libov_*so .local/install/lib/ov_msckf/run_subscribe_msckf > .local/proof/build.sha256
ldd .local/install/lib/ov_msckf/run_subscribe_msckf > .local/proof/ldd.txt
grep libov_ .local/proof/ldd.txt
if grep -q 'not found' .local/proof/ldd.txt; then exit 1; fi
check_space
