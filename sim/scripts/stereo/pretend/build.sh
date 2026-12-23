#!/bin/sh
# libcamera with pretend.cpp for its only cameras.
#
#     build.sh LIBCAMERA          its source, 0.7.0; LIBCAMERA/build/src/py then goes on PYTHONPATH
#
# Needs a C++ compiler, meson, ninja, pybind11 2.13 (3 will not do), and what is needed to compile against libyaml and OpenSSL.
set -e
here=$(cd "$(dirname "$0")" && pwd)
lc=$1
cp "$here/pretend.cpp" "$lc/src/libcamera/pipeline/virtual/pretend.cpp"
printf "libcamera_internal_sources += files(['pretend.cpp'])\n" > "$lc/src/libcamera/pipeline/virtual/meson.build"
# that this computer has no media device is no error
sed -i '/<< "No valid sysfs media device directory";/,/return -ENODEV;/s/return -ENODEV;/return 0;/' "$lc/src/libcamera/device_enumerator_sysfs.cpp"
# these two cameras need no libyuv
sed -i "s/^if (pipelines.contains('virtual') or/if (false or/" "$lc/src/meson.build"
# but the controls that are the Raspberry Pi's own
sed -i "s/'rpi\/pisp': 'control_ids_rpi.yaml'/'virtual': 'control_ids_rpi.yaml'/" "$lc/include/libcamera/meson.build"
[ -d "$lc/build" ] || meson setup "$lc/build" "$lc" --buildtype=release -Dpipelines=virtual -Dipas= -Dpycamera=enabled -Dcam=disabled -Dqcam=disabled \
    -Dgstreamer=disabled -Ddocumentation=disabled -Dlc-compliance=disabled -Dtracing=disabled -Dudev=disabled -Dv4l2=disabled -Dlibunwind=disabled \
    -Drpi-awb-nn=disabled
ninja -C "$lc/build"
