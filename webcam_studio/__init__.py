"""Webcam Studio: private virtual webcam with background matting, auto-zoom and overlays."""
import os

# OpenCV's Media Foundation backend can hang for a long time while opening some
# webcams (observed with a Logitech BRIO) when hardware transforms are enabled.
# Must be set before OpenCV opens the first camera.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
