import cv2  # opencv
import numpy as np

# OBJECT CLASSIFICATION PROGRAM FOR LAPTOP WEBCAM

winName = "LAPTOP CAMERA"
cv2.namedWindow(winName, cv2.WINDOW_AUTOSIZE)

# Load class names
classNames = []
classFile = "coco.names"
with open(classFile, "rt") as f:
    classNames = f.read().rstrip("\n").split("\n")

# Load model
configPath = "ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt"
weightsPath = "frozen_inference_graph.pb"

net = cv2.dnn_DetectionModel(weightsPath, configPath)
net.setInputSize(320, 320)
net.setInputScale(1.0 / 127.5)
net.setInputMean((127.5, 127.5, 127.5))
net.setInputSwapRB(True)

# Open laptop webcam (0 is usually the default camera)
cap = cv2.VideoCapture(1)

# Optional: set resolution (adjust as needed)
# cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
# cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

while True:
    success, img = cap.read()
    if not success:
        print("Failed to read from webcam")
        break

    # Rotate if you want a specific orientation (optional)
    # img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)

    classIds, confs, bbox = net.detect(img, confThreshold=0.5)
    # print(classIds, bbox)

    if len(classIds) != 0:
        for classId, confidence, box in zip(classIds.flatten(), confs.flatten(), bbox):
            cv2.rectangle(img, box, color=(0, 255, 0), thickness=3)
            cv2.putText(
                img,
                classNames[classId - 1],
                (box[0] + 10, box[1] + 30),
                cv2.FONT_HERSHEY_COMPLEX,
                1,
                (0, 255, 0),
                2,
            )

    cv2.imshow(winName, img)

    # wait for ESC to be pressed to end the program
    tecla = cv2.waitKey(5) & 0xFF
    if tecla == 27:
        break

cap.release()
cv2.destroyAllWindows()
