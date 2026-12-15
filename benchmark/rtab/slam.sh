#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
prefix=$PWD/local/opt/ros/humble
lib=$prefix/lib/x86_64-linux-gnu
export LD_LIBRARY_PATH="$lib:/opt/ros/humble/lib/x86_64-linux-gnu:/opt/ros/humble/lib"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum -c flow/params.sha256
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
if [[ $# == 0 ]]; then set -- {straight,turn,static,rectangle,long,texture,speed20,speed35,speed60}-1; fi
for mode in default flow; do
  flags=()
  if [[ $mode == flow ]]; then flags=(-DRTAB_FLOW); fi
  /usr/bin/g++ -std=c++17 -O2 "${flags[@]}" odometry.cpp -I"$prefix/include/rtabmap-0.23" \
    -I/usr/include/{opencv4,eigen3,pcl-1.12} -L"$lib" -lrtabmap_core -lrtabmap_utilite \
    -lopencv_core -lopencv_imgproc -o "$work/odometry"
  out=../slam_640x480_30fps/rtab/$mode
  mkdir -p "$out/.runtime"
  for name; do
    dir=../new-data/$name
    [[ -e $dir/DONE ]] || { echo "Missing $dir/DONE" >&2; exit 1; }
    echo "$mode $name"
    "$work/odometry" "$dir" "$work/$name" "$work/$name.db"
    mv "$work/$name.db" "$out/.runtime/"
    mv "$work/$name".{odom.tum,tum,status.csv,graph.csv} "$out/"
  done
done
