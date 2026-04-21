from flask import Flask, render_template, Response
import cv2
import numpy as np
import pyttsx3
from tensorflow.keras.models import load_model

app = Flask(__name__)

# Load model
model = load_model("isl_model.h5")

engine = pyttsx3.init()

classes = [
'0','1','2','3','4','5','6','7','8','9',
'A','B','C','D','E','F','G','H','I','J',
'K','L','M','N','O','P','Q','R','S','T',
'U','V','W','X','Y','Z'
]

# Camera (lower resolution = faster)
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)

output_text = ""
last_pred = ""
stable_count = 0
frame_count = 0
label = ""
confidence = 0


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/clear')
def clear():
    global output_text
    output_text = ""
    return "cleared"


@app.route('/speak')
def speak():
    global output_text
    if output_text.strip() != "":
        engine.say(output_text)
        engine.runAndWait()
    return "spoken"


def generate_frames():
    global output_text, last_pred, stable_count, frame_count, label, confidence

    while True:

        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame,1)

        h, w, _ = frame.shape

        # Wide ROI for both hands
        x1 = int(w * 0.55)
        y1 = int(h * 0.25)
        x2 = int(w * 0.95)
        y2 = int(h * 0.80)

        roi = frame[y1:y2, x1:x2]

        # run model only every 3 frames (speed boost)
        frame_count += 1

        if frame_count % 3 == 0:

            img = cv2.resize(roi,(64,64), interpolation=cv2.INTER_AREA)
            img = np.reshape(img,(1,64,64,3))

            prediction = model.predict(img, verbose=0)

            confidence = np.max(prediction)

            if confidence < 0.95:
                label = ""
            else:
                label = classes[np.argmax(prediction)]

            # stability logic
            if label == last_pred and label != "":
                stable_count += 1
            else:
                stable_count = 0

            if stable_count >= 12:
                output_text += label
                stable_count = 0

            last_pred = label

        # draw ROI
        cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)

        display_label = label if label != "" else "Waiting..."

        cv2.putText(frame,"Current: "+display_label,(30,50),
                    cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

        cv2.putText(frame,"Output: "+output_text,(30,100),
                    cv2.FONT_HERSHEY_SIMPLEX,1,(255,0,0),2)

        cv2.putText(frame,f"Conf: {confidence:.2f}",(30,150),
                    cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,255,0),2)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == "__main__":
    app.run(debug=True)