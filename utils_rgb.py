import cv2
import numpy as np

def nothing(x):
    pass

# 트랙바 창 생성
cv2.namedWindow("Trackbars")
cv2.createTrackbar("L-R", "Trackbars", 0, 255, nothing)
cv2.createTrackbar("L-G", "Trackbars", 0, 255, nothing)
cv2.createTrackbar("L-B", "Trackbars", 0, 255, nothing)
cv2.createTrackbar("U-R", "Trackbars", 255, 255, nothing)
cv2.createTrackbar("U-G", "Trackbars", 255, 255, nothing)
cv2.createTrackbar("U-B", "Trackbars", 255, 255, nothing)

# 비디오 열고 첫 프레임만 가져오기
video_path = "data_1/Left.avi"
cap = cv2.VideoCapture(video_path)
ret, frame = cap.read()
cap.release()  # 첫 프레임만 쓰니까 바로 닫음

# 창 생성 및 크기 고정
cv2.namedWindow("Original", cv2.WINDOW_NORMAL)
cv2.namedWindow("Mask", cv2.WINDOW_NORMAL)
cv2.namedWindow("Segmented_Result", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Original", 640, 400)
cv2.resizeWindow("Mask", 640, 400)
cv2.resizeWindow("Segmented_Result", 640, 400)

while True:
    # 트랙바에서 RGB 범위 읽기
    l_r = cv2.getTrackbarPos("L-R", "Trackbars")
    l_g = cv2.getTrackbarPos("L-G", "Trackbars")
    l_b = cv2.getTrackbarPos("L-B", "Trackbars")
    u_r = cv2.getTrackbarPos("U-R", "Trackbars")
    u_g = cv2.getTrackbarPos("U-G", "Trackbars")
    u_b = cv2.getTrackbarPos("U-B", "Trackbars")

    lower = np.array([l_b, l_g, l_r])  # OpenCV는 BGR 순서
    upper = np.array([u_b, u_g, u_r])

    # 마스크 및 결과 이미지 생성
    mask = cv2.inRange(frame, lower, upper)
    result = cv2.bitwise_and(frame, frame, mask=mask)

    # 시각화
    cv2.imshow("Original", frame)
    cv2.imshow("Mask", mask)
    cv2.imshow("Segmented_Result", result)

    key = cv2.waitKey(1)
    if key == ord('q'):
        break

cv2.destroyAllWindows()
print(l_r, l_g, l_b, u_r, u_g, u_b)



# video_path = "data_1/Left.avi"
# cap = cv2.VideoCapture(video_path)
#
# cv2.namedWindow("Original", cv2.WINDOW_NORMAL)
# cv2.namedWindow("Mask", cv2.WINDOW_NORMAL)
# cv2.namedWindow("Segmented_Result", cv2.WINDOW_NORMAL)
# cv2.resizeWindow("Original", 640, 400)
# cv2.resizeWindow("Mask", 640, 400)
# cv2.resizeWindow("Segmented_Result", 640, 400)
# while cap.isOpened():
#     ret, frame = cap.read()
#     if not ret:
#         break
#
#     # l_r, l_g, l_b, u_r, u_g, u_b = 33, 54, 0, 114, 255, 21
#     l_r, l_g, l_b, u_r, u_g, u_b = 0, 0, 92, 62, 46, 255
#     lower = np.array([l_b, l_g, l_r])  # OpenCV는 BGR 순서
#     upper = np.array([u_b, u_g, u_r])
#
#     # 마스크 및 결과 이미지 생성
#     mask = cv2.inRange(frame, lower, upper)
#     result = cv2.bitwise_and(frame, frame, mask=mask)
#
#     # 시각화
#     cv2.imshow("Original", frame)
#     cv2.imshow("Mask", mask)
#     cv2.imshow("Segmented_Result", result)
#
#     key = cv2.waitKey(1)
#     if key == ord('q'):
#         break
#     if key == ord('n'):
#         continue
#
#
# cap.release()  # 첫 프레임만 쓰니까 바로 닫음
#
#
# print(l_r, l_g, l_b, u_r, u_g, u_b)
# "연두색: 33 54 0 114 255 21"
# "파란색: 0 0 92 62 46 255"