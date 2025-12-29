import cv2 as cv
import numpy as np

cap = cv.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)

    # BLUE
    lower_blue = np.array([110,50,50])
    upper_blue = np.array([130,255,255])
    mask_blue = cv.inRange(hsv, lower_blue, upper_blue)

    # GREEN
    lower_green = np.array([50,100,100])
    upper_green = np.array([70,255,255])
    mask_green = cv.inRange(hsv, lower_green, upper_green)

    # RED (đỏ có 2 khoảng HSV)
    lower_red1 = np.array([0,100,100])
    upper_red1 = np.array([10,255,255])
    lower_red2 = np.array([170,100,100])
    upper_red2 = np.array([179,255,255])
    mask_red1 = cv.inRange(hsv, lower_red1, upper_red1)
    mask_red2 = cv.inRange(hsv, lower_red2, upper_red2)
    mask_red = mask_red1 | mask_red2

    # Gộp tất cả mask
    mask = mask_blue | mask_green | mask_red

    result = cv.bitwise_and(frame, frame, mask=mask)

    cv.imshow("Frame", frame)
    cv.imshow("Mask", mask)
    cv.imshow("Result", result)

    if cv.waitKey(5) & 0xFF == 27:
        break

cap.release()
cv.destroyAllWindows()
