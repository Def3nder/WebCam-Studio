"""Webcam Studio: private virtual webcam with background matting, auto-zoom and overlays."""
import os

# OpenCV's Media Foundation backend can hang for a long time while opening some
# webcams (observed with a Logitech BRIO) when hardware transforms are enabled.
# Must be set before OpenCV opens the first camera.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2  # noqa: E402 - after the environment variable above

# By default OpenCV spreads every small step over all processor cores. The steps here take about a millisecond, so
# most of that is threads waiting for each other: four give the same frame rate for about half the processor load.
cv2.setNumThreads(min(4, cv2.getNumberOfCPUs()))
