import cv2
import numpy as np
from skimage.morphology import skeletonize


def load_road_mask(path):
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    if mask is None:
        raise FileNotFoundError(path)

    # DeepGlobe masks are binary road/non-road masks.
    # Convert everything > 0 to road.
    mask = mask > 0

    return mask


def make_skeleton(mask):
    skeleton = skeletonize(mask)

    return skeleton


if __name__ == "__main__":

    mask = load_road_mask("example_mask.png")

    skeleton = make_skeleton(mask)

    cv2.imwrite(
        "example_skeleton.png",
        (skeleton.astype(np.uint8) * 255)
    )

    print("Mask shape:", mask.shape)
    print("Road pixels:", mask.sum())
    print("Skeleton pixels:", skeleton.sum())