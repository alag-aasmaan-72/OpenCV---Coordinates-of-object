import cv2
import numpy as np


# ============================================================
# CONFIG
# ============================================================

IMAGE_PATH = "a_clean_minimalist_abstract_vector_graphic_style.png"

OUTPUT_SIZE = 900


# ============================================================
# STEP 1: LOAD IMAGE
# ============================================================

image = cv2.imread("img.png")

if image is None:
    print("ERROR: Image could not be loaded.")
    exit()

print("Original image size:", image.shape)


# ============================================================
# STEP 2: SELECT 4 CORNER POINTS
# ============================================================

points = []


def mouse_callback(event, x, y, flags, param):

    if event == cv2.EVENT_LBUTTONDOWN:

        if len(points) < 4:

            points.append([x, y])

            print(f"Point {len(points)}: ({x}, {y})")

            # Draw selected point
            cv2.circle(image_display, (x, y), 8, (0, 0, 255), -1)

            cv2.imshow("Select 4 Corners", image_display)


image_display = image.copy()

cv2.namedWindow("Select 4 Corners")
cv2.setMouseCallback("Select 4 Corners", mouse_callback)

print("\nSelect the 4 corners in this order:")
print("1. TOP-LEFT")
print("2. TOP-RIGHT")
print("3. BOTTOM-RIGHT")
print("4. BOTTOM-LEFT")
print("\nPress ENTER after selecting all 4 points.")

cv2.imshow("Select 4 Corners", image_display)


while True:

    key = cv2.waitKey(1) & 0xFF

    if key == 13:       # ENTER
        break

    if key == 27:       # ESC
        cv2.destroyAllWindows()
        exit()


cv2.destroyWindow("Select 4 Corners")


if len(points) != 4:

    print("ERROR: You must select exactly 4 points.")
    exit()


# ============================================================
# STEP 3: PERSPECTIVE TRANSFORMATION
# ============================================================

src_points = np.float32(points)

dst_points = np.float32([
    [0, 0],
    [OUTPUT_SIZE, 0],
    [OUTPUT_SIZE, OUTPUT_SIZE],
    [0, OUTPUT_SIZE]
])


matrix = cv2.getPerspectiveTransform(
    src_points,
    dst_points
)


warped = cv2.warpPerspective(
    image,
    matrix,
    (OUTPUT_SIZE, OUTPUT_SIZE)
)


cv2.imwrite("warped_900x900.png", warped)

print("\nPerspective transformation complete.")
print("Warped image size:", warped.shape)


# ============================================================
# STEP 4: DETECT COLORED CIRCLES
# ============================================================

# Convert BGR -> HSV

hsv = cv2.cvtColor(warped, cv2.COLOR_BGR2HSV)


# White background has very low saturation.
# Colored circles have relatively high saturation.

lower = np.array([0, 80, 50])
upper = np.array([179, 255, 255])


mask = cv2.inRange(
    hsv,
    lower,
    upper
)


# ============================================================
# STEP 5: CLEAN MASK
# ============================================================

kernel = np.ones((5, 5), np.uint8)

mask = cv2.morphologyEx(
    mask,
    cv2.MORPH_OPEN,
    kernel
)

mask = cv2.morphologyEx(
    mask,
    cv2.MORPH_CLOSE,
    kernel
)


# ============================================================
# STEP 6: FIND CONTOURS
# ============================================================

contours, hierarchy = cv2.findContours(
    mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)


# ============================================================
# STEP 7: FIND CENTER OF EACH CIRCLE
# ============================================================

circle_centers = []

for contour in contours:

    area = cv2.contourArea(contour)

    # Ignore tiny noise
    if area < 500:
        continue


    # Moments
    M = cv2.moments(contour)


    if M["m00"] == 0:
        continue


    # Center
    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])


    # Circularity check
    perimeter = cv2.arcLength(
        contour,
        True
    )

    if perimeter == 0:
        continue


    circularity = (
        4 * np.pi * area
        / (perimeter * perimeter)
    )


    # Circle should have reasonably high circularity
    if circularity < 0.65:
        continue


    circle_centers.append(
        (cx, cy, area, circularity)
    )


# ============================================================
# STEP 8: SORT CENTERS
# ============================================================

# Sort from top to bottom, then left to right

circle_centers.sort(
    key=lambda p: (p[1], p[0])
)


# ============================================================
# STEP 9: PRINT COORDINATES
# ============================================================

print("\n================================")
print("CIRCLE CENTERS")
print("================================")

for i, (cx, cy, area, circularity) in enumerate(
    circle_centers,
    start=1
):

    print(
        f"Circle {i}: "
        f"({cx}, {cy})"
    )


print("\nTotal circles detected:",
      len(circle_centers))


# ============================================================
# STEP 10: DRAW CENTERS
# ============================================================

result = warped.copy()


for i, (cx, cy, area, circularity) in enumerate(
    circle_centers,
    start=1
):

    # Draw center
    cv2.circle(
        result,
        (cx, cy),
        6,
        (0, 0, 0),
        -1
    )


    # Draw coordinate text
    text = f"{i}: ({cx},{cy})"

    cv2.putText(
        result,
        text,
        (cx + 10, cy),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 0),
        2,
        cv2.LINE_AA
    )


# ============================================================
# STEP 11: SHOW RESULTS
# ============================================================

cv2.imshow(
    "900x900 Warped Image",
    warped
)

cv2.imshow(
    "Detected Circle Centers",
    result
)

cv2.imshow(
    "Circle Mask",
    mask
)


cv2.imwrite(
    "detected_centers.png",
    result
)


print("\nFiles saved:")
print("warped_900x900.png")
print("detected_centers.png")

print("\nPress any key to exit.")

cv2.waitKey(0)
cv2.destroyAllWindows()