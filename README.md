# ReLNav-DSG workstation source snapshot (2026-12-13)

This branch captures workstation source, including RGB-D BoW synchronization
and launch wiring, local OpenVINS R3 changes, and local build/dependency fixes.
It is a source snapshot, not a navigation or hardware acceptance release.
The standalone Gazebo environment stays on the simulation/go2-gazebo branch.
Recordings, models, build, install, and log outputs are not included.

## Recreate the patched dependencies

From a fresh checkout, with Git and vcstool installed, run:

    vcs import src/third_party < src/third_party/relnav.repos
    python3 src/third_party/apply_local_patches.py

The upstream gitlinks and vcstool manifest remain pinned. Workstation changes
are checked-in patches, not pointers to unpublished commits. The helper checks
all base commits and pending patches first, applies them, then verifies the
resulting SHA-256 hashes. Use a fresh checkout instead of applying this over
unrelated local modifications. Other original ROS 2 and hardware dependencies
are still needed to build and run the project.

Publication checks verified that each patch reproduces the workstation source
against its pinned base. Full rebuild and runtime acceptance were not rerun.
