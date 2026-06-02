from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os
from ultralytics import YOLO
import cv2
import numpy as np

# Flask setup
app = Flask(__name__, static_folder=".", static_url_path="")
CORS(app)

# YOLOv8 model
model = YOLO("yolov8n.pt")

UPLOAD_FOLDER = "uploads"
RESULT_FOLDER = "results"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# --------------------------------------------------
# Serve Frontend
# --------------------------------------------------
@app.route("/")
def home():
    return send_from_directory(".", "index.html")

# --------------------------------------------------
# Improved Traffic Light Color Detection
# --------------------------------------------------
def detect_traffic_light_color(crop):
    if crop is None or crop.size == 0:
        return "Unknown"

    # Resize for stability
    crop = cv2.resize(crop, (60, 180), interpolation=cv2.INTER_AREA)

    # Preprocessing
    blur = cv2.GaussianBlur(crop, (5, 5), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

    # Define HSV ranges (broadened + adjusted for daylight)
    red_lower1 = np.array([0, 80, 60])
    red_upper1 = np.array([15, 255, 255])
    red_lower2 = np.array([160, 80, 60])
    red_upper2 = np.array([180, 255, 255])

    yellow_lower = np.array([16, 70, 70])
    yellow_upper = np.array([40, 255, 255])

    green_lower = np.array([41, 40, 40])
    green_upper = np.array([95, 255, 255])

    # Create masks
    mask_red = cv2.inRange(hsv, red_lower1, red_upper1) + cv2.inRange(hsv, red_lower2, red_upper2)
    mask_yellow = cv2.inRange(hsv, yellow_lower, yellow_upper)
    mask_green = cv2.inRange(hsv, green_lower, green_upper)

    # Morphological filtering
    kernel = np.ones((5, 5), np.uint8)
    mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_OPEN, kernel)
    mask_yellow = cv2.morphologyEx(mask_yellow, cv2.MORPH_OPEN, kernel)
    mask_green = cv2.morphologyEx(mask_green, cv2.MORPH_OPEN, kernel)

    # Calculate pixel areas
    red_area = np.sum(mask_red > 0)
    yellow_area = np.sum(mask_yellow > 0)
    green_area = np.sum(mask_green > 0)

    # Debug (optional)
    # print(f"Red:{red_area}, Yellow:{yellow_area}, Green:{green_area}")

    # Decide based on the dominant color
    max_color = max(red_area, yellow_area, green_area)
    if max_color < 50:  # too small to be sure
        return "Unknown"
    elif max_color == red_area:
        return "Red"
    elif max_color == yellow_area:
        return "Yellow"
    else:
        return "Green"

# --------------------------------------------------
# Image Upload and YOLO Detection
# --------------------------------------------------
@app.route("/upload_image", methods=["POST"])
def upload_image():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    results = model(filepath)
    img = cv2.imread(filepath)
    detections = []

    for result in results:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            if label.lower() == "traffic light":
                crop = img[y1:y2, x1:x2]
                color = detect_traffic_light_color(crop)
                label = f"Traffic Light ({color})"

            detections.append({
                "label": label,
                "confidence": round(conf, 2)
            })

            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, f"{label} {conf:.2f}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    output_path = os.path.join(RESULT_FOLDER, file.filename)
    cv2.imwrite(output_path, img)

    return jsonify({
        "image_url": f"/results/{file.filename}",
        "detections": detections
    })

# --------------------------------------------------
# Serve result image
# --------------------------------------------------
@app.route("/results/<path:filename>")
def get_result_image(filename):
    return send_from_directory(RESULT_FOLDER, filename)

# --------------------------------------------------
# Run server
# --------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)

