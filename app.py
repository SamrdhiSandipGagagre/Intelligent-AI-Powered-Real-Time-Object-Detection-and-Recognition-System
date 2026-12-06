
from flask import Flask, render_template, request, jsonify
from ultralytics import YOLO
from pathlib import Path
import cv2
import numpy as np
import uuid
import base64

# ---------------------------------
# 1. Flask Application Setup
# ---------------------------------

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR / "runs" / "object_detection" / "weights" / "best.pt"
)

RESULT_FOLDER = BASE_DIR / "static" / "results"
RESULT_FOLDER.mkdir(parents=True, exist_ok=True)

app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024


# ---------------------------------
# 2. Load YOLO Model
# ---------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"YOLO model not found: {MODEL_PATH}"
    )

model = YOLO(str(MODEL_PATH))

print("YOLO model loaded successfully!")


# ---------------------------------
# 3. Confidence Function
# ---------------------------------

def get_confidence():

    try:
        confidence = float(
            request.form.get("confidence", 0.75)
        )

        return max(0.1, min(confidence, 1.0))

    except (TypeError, ValueError):
        return 0.75


# ---------------------------------
# 4. Object Detection Function
# ---------------------------------

def detect_objects(frame, confidence):

    results = model.predict(
        source=frame,
        conf=confidence,
        verbose=False
    )

    result = results[0]

    output = result.plot()

    detected_objects = []

    if result.boxes is not None:

        for box in result.boxes:

            class_id = int(box.cls[0])

            object_name = model.names[class_id]

            score = float(box.conf[0])

            detected_objects.append({

                "name": object_name,

                "confidence": round(score * 100, 2)

            })

    return output, detected_objects


# ---------------------------------
# 5. Convert Image to Base64
# ---------------------------------

def image_to_base64(image):

    success, buffer = cv2.imencode(
        ".jpg",
        image
    )

    if not success:
        raise ValueError(
            "Unable to encode detection image."
        )

    encoded = base64.b64encode(
        buffer
    ).decode("utf-8")

    return "data:image/jpeg;base64," + encoded


# ---------------------------------
# 6. Home Page
# ---------------------------------

@app.route("/")
def home():

    return render_template("index.html")


# ---------------------------------
# 7. Image Detection
# ---------------------------------

@app.route("/detect/image", methods=["POST"])
def detect_image():

    if "image" not in request.files:

        return jsonify({
            "error": "Please upload an image."
        }), 400

    uploaded_file = request.files["image"]

    if uploaded_file.filename == "":

        return jsonify({
            "error": "No image selected."
        }), 400

    file_bytes = np.frombuffer(
        uploaded_file.read(),
        np.uint8
    )

    image = cv2.imdecode(
        file_bytes,
        cv2.IMREAD_COLOR
    )

    if image is None:

        return jsonify({
            "error": "Invalid image file."
        }), 400

    try:

        confidence = get_confidence()

        output, detected_objects = detect_objects(
            image,
            confidence
        )

        return jsonify({

            "success": True,

            "image": image_to_base64(output),

            "objects": detected_objects,

            "total_objects": len(detected_objects)

        })

    except Exception as error:

        return jsonify({
            "error": str(error)
        }), 500


# ---------------------------------
# 8. Live Camera Detection
# ---------------------------------

@app.route("/detect/frame", methods=["POST"])
def detect_frame():

    if "frame" not in request.files:

        return jsonify({
            "error": "Camera frame not received."
        }), 400

    file_bytes = np.frombuffer(
        request.files["frame"].read(),
        np.uint8
    )

    frame = cv2.imdecode(
        file_bytes,
        cv2.IMREAD_COLOR
    )

    if frame is None:

        return jsonify({
            "error": "Invalid camera frame."
        }), 400

    try:

        confidence = get_confidence()

        output, detected_objects = detect_objects(
            frame,
            confidence
        )

        return jsonify({

            "success": True,

            "image": image_to_base64(output),

            "objects": detected_objects,

            "total_objects": len(detected_objects)

        })

    except Exception as error:

        return jsonify({
            "error": str(error)
        }), 500


# ---------------------------------
# 9. Video Detection
# ---------------------------------

@app.route("/detect/video", methods=["POST"])
def detect_video():

    if "video" not in request.files:

        return jsonify({
            "error": "Please upload a video."
        }), 400

    uploaded_file = request.files["video"]

    if uploaded_file.filename == "":

        return jsonify({
            "error": "No video selected."
        }), 400

    # Temporary input video
    input_path = BASE_DIR / f"input_{uuid.uuid4().hex}.mp4"

    # Output video
    output_name = f"detected_{uuid.uuid4().hex}.mp4"

    output_path = RESULT_FOLDER / output_name

    uploaded_file.save(str(input_path))

    cap = cv2.VideoCapture(str(input_path))

    if not cap.isOpened():

        input_path.unlink(missing_ok=True)

        return jsonify({
            "error": "Unable to open video file."
        }), 400

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not fps or fps <= 0:
        fps = 20.0

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    if width <= 0 or height <= 0:

        cap.release()

        input_path.unlink(missing_ok=True)

        return jsonify({
            "error": "Invalid video dimensions."
        }), 400

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():

        cap.release()

        input_path.unlink(missing_ok=True)

        return jsonify({
            "error": "Unable to create output video."
        }), 500

    confidence = get_confidence()

    object_counts = {}

    total_frames = 0

    try:

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            output, detected_objects = detect_objects(
                frame,
                confidence
            )

            writer.write(output)

            total_frames += 1

            # Count detected objects
            for item in detected_objects:

                name = item["name"]

                object_counts[name] = (
                    object_counts.get(name, 0) + 1
                )

    except Exception as error:

        output_path.unlink(missing_ok=True)

        return jsonify({
            "error": str(error)
        }), 500

    finally:

        cap.release()

        writer.release()

        input_path.unlink(missing_ok=True)

    if total_frames == 0:

        output_path.unlink(missing_ok=True)

        return jsonify({
            "error": "No video frames found."
        }), 400

    # Convert dictionary into list for frontend
    video_objects = [

        {
            "name": name,
            "count": count
        }

        for name, count in object_counts.items()

    ]

    return jsonify({

        "success": True,

        "video_url": f"/static/results/{output_name}",

        "total_frames": total_frames,

        "objects": video_objects,

        "total_objects": sum(object_counts.values())

    })


# ---------------------------------
# 10. File Size Error
# ---------------------------------

@app.errorhandler(413)
def file_too_large(error):

    return jsonify({

        "error": "File is too large. Maximum size is 100 MB."

    }), 413


# ---------------------------------
# 11. Run Flask Application
# ---------------------------------

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5001,
        debug=True,
        use_reloader=False
    )
