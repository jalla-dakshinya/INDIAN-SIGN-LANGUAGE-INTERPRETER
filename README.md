
# 🤟 Indian Sign Language (ISL) Recognition System

## 📖 Overview

This project implements an **Indian Sign Language (ISL) Recognition System** using computer vision and machine learning. It detects hand gestures through a webcam and translates them into **text output in real-time**, helping bridge communication between hearing-impaired individuals and others.

---

## 🎯 Objectives

* Recognize ISL gestures using live camera input
* Convert gestures into readable text
* Provide an assistive communication tool
* Apply machine learning in real-world accessibility problems

---

## 🧰 Tech Stack

* **Language:** Python
* **Libraries:** OpenCV, NumPy, TensorFlow/Keras, Mediapipe
* **Tools:** VS Code / Jupyter Notebook

---

## ⚙️ How It Works

### 1. Data Collection

* Captured images of ISL gestures
* Created a labeled dataset

### 2. Preprocessing

* Hand segmentation
* Image resizing and normalization

### 3. Feature Extraction

* Hand landmark detection using Mediapipe
* Extracted gesture-specific features

### 4. Model Training

* Used CNN (Convolutional Neural Network)
* Trained model to classify gestures

### 5. Real-Time Prediction

* Webcam captures live input
* Model predicts gesture
* Output displayed as text

---

## 🚀 Features

* Real-time gesture recognition
* Supports ISL alphabets/words
* Simple and interactive interface
* Expandable for more gestures

---

## 📊 Results

* Good accuracy for trained gestures
* Works best under proper lighting
* Fast real-time predictions

---

## ⚠️ Limitations

* Sensitive to lighting conditions
* Limited dataset affects accuracy
* Complex gestures may not be detected

---

## 🔮 Future Improvements

* Add Text-to-Speech output
* Increase dataset size
* Improve model accuracy
* Build mobile/web application

---

## 🛠️ Installation & Setup

```bash
# Clone the repository
git clone https://github.com/your-username/isl-recognition.git

# Navigate to project folder
cd isl-recognition

# Install dependencies
pip install -r requirements.txt

# Run the project
python main.py
```

---

## 📂 Project Structure

```
isl-recognition/
│── dataset/
│── model/
│── main.py
│── requirements.txt
│── README.md
```

---


## 📌 Conclusion

This project highlights how **AI + Computer Vision** can improve accessibility and inclusivity by enabling seamless communication through sign language recognition.

