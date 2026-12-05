import cv2
import numpy as np

IMG_SIZE = 224

def preprocess_leaf_image(image_bgr):
    # 1. BGR to HSV for leaf color segmentation (OpenCV)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    lower_leaf = np.array([10, 20, 20])
    upper_leaf = np.array([95, 255, 255])
    mask = cv2.inRange(hsv, lower_leaf, upper_leaf)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    leaf_ratio = np.count_nonzero(mask) / float(mask.size)
    segmented = cv2.bitwise_and(image_bgr, image_bgr, mask=mask) if leaf_ratio > 0.15 else image_bgr

    # 2. Convert BGR -> RGB, Resize & Normalize [0, 1]
    rgb = cv2.cvtColor(segmented, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE))
    normalized = resized.astype("float32") / 255.0
    return normalized, leaf_ratio
