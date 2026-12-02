import cv2
import numpy as np
import os

folder = os.path.dirname(os.path.abspath(__file__))
video_path = os.path.join(folder, "car.mp4")
cap = cv2.VideoCapture(video_path)

CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
CHAR_SiZE = (20, 20)

def normalise(img):
    img = cv2.resize(img, CHAR_SiZE)
    return img.reshape(1, -1).astype("float32")

def train_knn():
    fonts = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_PLAIN, cv2.FONT_HERSHEY_DUPLEX]
    samples = []
    labels = []
    for i, c in enumerate(CHARS):
        for font in fonts:
            for thickness in (2, 3, 4):
                canvas = np.zeros((90, 90), np.uint8)
                cv2.putText(canvas, c, (5, 70), font, 2.5, (255, 255, 255), thickness)
                x, y, w, h = cv2.boundingRect(canvas)
                samples.append(normalise(canvas[y:y + h, x:x + w])[0])
                labels.append(i)
    knn = cv2.ml.KNearest_create()
    knn.train(np.array(samples), cv2.ml.ROW_SAMPLE, np.array(labels, dtype="float32"))
    return knn

knn = train_knn()


while True:
    ok, frame = cap.read()

    if not ok:
        break 

    frame = cv2.resize(frame, None, fx=0.5, fy=0.5)

    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.bilateralFilter(grey, 11, 17, 17)
    edge = cv2.Canny(blurred, 30, 200)
    contours, _ = cv2.findContours(edge.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]

    output = frame.copy()
    for c in contours:
        perimeter = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.018 * perimeter, True)
        if len(approx) == 4:
            x, y, w, h = cv2.boundingRect(approx)
            
            if 2.5 < w / h < 5.0:


                plate = grey[y:y + h, x:x + w]
                plate = cv2.resize(plate, (400, 100))
                _, thresh = cv2.threshold(plate, 127, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
                char_conours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                boxes = []
                for c in char_conours:
                 cx, cy, cw, ch = cv2.boundingRect(c)
                 if 20 < ch < 80 and 5 < cw < ch:
                     boxes.append((cx, cy, cw, ch))
                boxes.sort()

                text = ""
                if 4 <= len(boxes) <= 8:
                    for (cx, cy, cw, ch) in boxes:
                        char_img = thresh[cy:cy + ch, cx:cx + cw]
                        _, result, _, _ = knn.findNearest(normalise(char_img), k=3)
                        text += CHARS[int(result[0][0])]
                    print("plate text:", text)
                    cv2.drawContours(output, [approx], -1, (0, 255, 0), 3)
                    cv2.putText(output, text, (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)


                plate_view = cv2.cvtColor(plate, cv2.COLOR_GRAY2BGR)
                for (cx, cy, cw, ch) in boxes:
                    cv2.rectangle(plate_view, (cx, cy), (cx + cw, cy + ch), (0, 255, 0), 2)

                print("detected characters:", len(boxes))
                cv2.imshow("plate", plate_view)
                cv2.imshow("thresh", thresh)

    cv2.imshow("Video", frame)
    cv2.imshow("grey", grey)
    cv2.imshow("blurred", blurred)
    cv2.imshow("edge", edge)
    cv2.imshow("contours", output)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
