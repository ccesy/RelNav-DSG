#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
prefix=$PWD/local/opt/ros/humble
lib=$prefix/lib/x86_64-linux-gnu
export LD_LIBRARY_PATH="$lib:/opt/ros/humble/lib/x86_64-linux-gnu:/opt/ros/humble/lib"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [[ ! -e $lib/librtabmap_core.so ]]; then
  pkg=ros-humble-rtabmap_0.23.14-2jammy.20261105.211859_amd64.deb
  [[ -f $pkg ]] || apt-get download ros-humble-rtabmap=0.23.14-2jammy.20261105.211859
  echo "4d8a64f297e20bdff19aeaa37a5302d60b329bcb0b622adcbd4fc16419e87c3e  $pkg" | sha256sum -c -
  dpkg-deb -x "$pkg" local
fi
if [[ ! -x odometry || odometry.cpp -nt odometry || run.sh -nt odometry ]]; then
  /usr/bin/g++ -std=c++17 -O2 odometry.cpp -I"$prefix/include/rtabmap-0.23" -I/usr/include/{opencv4,eigen3,pcl-1.12} -L"$lib" -lrtabmap_core -lrtabmap_utilite -lopencv_core -lopencv_imgproc -o odometry
fi
mkdir -p results logs
if [[ $# == 0 ]]; then set -- {straight,turn,static,rectangle,long,texture,speed20,speed35,speed60}-1; fi
for name; do
  [[ $name == --build ]] && continue
  dir=../data/$name
  [[ -e $dir/DONE ]] || { echo "Missing $dir/DONE" >&2; exit 1; }
  ./odometry "$dir" "results/$name.tmp" >"logs/$name.log" 2>&1
  mv "results/$name.tmp.status.csv" "results/$name.status.csv"
  mv "results/$name.tmp.tum" "results/$name.tum"
  python3 gaps.py "$name"
  tail -1 "logs/$name.log"
done
