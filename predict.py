import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model

model = load_model("isl_model.h5")

classes = [
'0','1','2','3','4','5','6','7','8','9',
'A','B','C','D','E','F','G','H','I','J',
'K','L','M','N','O','P','Q','R','S','T',
'U','V','W','X','Y','Z'
]

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2)
mp_draw = mp.solutions.drawing_utils

output_text = ""
last_pred = ""
stable_count = 0
cooldown = 0
frame_skip = 0

while True:

    ret, frame = cap.read()
    frame = cv2.flip(frame,1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    label = ""
    confidence = 0

    if results.multi_hand_landmarks:

        h, w, _ = frame.shape
        x_coords = []
        y_coords = []

        # collect all landmark coordinates (both hands)
        for hand in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

            for lm in hand.landmark:
                x_coords.append(int(lm.x * w))
                y_coords.append(int(lm.y * h))

        x1, x2 = min(x_coords), max(x_coords)
        y1, y2 = min(y_coords), max(y_coords)

        pad = 40
        x1 = max(0, x1 - pad)
        y1 = max(0, y1 - pad)
        x2 = min(w, x2 + pad)
        y2 = min(h, y2 + pad)

        roi = frame[y1:y2, x1:x2]

        if roi.size != 0:

            # speed optimization
            frame_skip += 1

            if frame_skip % 3 == 0:

                img = cv2.resize(roi,(64,64), interpolation=cv2.INTER_AREA)
                img = np.reshape(img,(1,64,64,3))

                prediction = model.predict(img, verbose=0)

                confidence = np.max(prediction)

                if confidence > 0.95:
                    label = classes[np.argmax(prediction)]

        cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)

    # stability logic
    if label != "":

        if label == last_pred:
            stable_count += 1
        else:
            stable_count = 0

        if stable_count >= 10 and cooldown == 0:
            output_text += label
            stable_count = 0
            cooldown = 15

        last_pred = label

    if cooldown > 0:
        cooldown -= 1

    display_label = label if label != "" else "Waiting..."

    cv2.putText(frame,"Current: "+display_label,(20,50),
                cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

    cv2.putText(frame,"Output: "+output_text,(20,100),
                cv2.FONT_HERSHEY_SIMPLEX,1,(255,0,0),2)

    cv2.putText(frame,f"Confidence: {confidence:.2f}",(20,150),
                cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,255,0),2)

    cv2.imshow("Sign Language Interpreter",frame)

    key = cv2.waitKey(1)

    if key == 27:
        break

    if key == ord('c'):
        output_text = ""

cap.release()
cv2.destroyAllWindows()