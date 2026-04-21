import cv2
import os

videos = {
    "yes": "videos/yes.mp4",
    "good": "videos/good.mp4"
}

for word, video_path in videos.items():

    output_folder = f"dataset/{word}"
    os.makedirs(output_folder, exist_ok=True)

    cap = cv2.VideoCapture(video_path)

    count = 0
    saved = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if count % 5 == 0:
            filename = f"{output_folder}/img_{saved}.jpg"
            cv2.imwrite(filename, frame)
            saved += 1

        count += 1

    cap.release()

    print(f"{word} → Frames extracted: {saved}")