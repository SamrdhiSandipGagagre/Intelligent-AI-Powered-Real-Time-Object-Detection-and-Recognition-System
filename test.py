from ultralytics import YOLO
import cv2
import os

# Load trained model
MODEL_PATH = "runs/object_detection/weights/best.pt"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Trained model best.pt not found. Please run train.py first."
    )

model = YOLO(MODEL_PATH)

print("YOLO Model Loaded Successfully!")

print("\n===================================")
print(" REAL-TIME OBJECT DETECTION TESTING")
print("===================================")

print("1. Image Testing")
print("2. Video Testing")
print("3. Webcam Testing")

choice = input("\nEnter your choice (1/2/3): ")

CONFIDENCE = 0.5

if choice == "1":

    image_path = input("Enter Image Path: ")

    if not os.path.exists(image_path):
        print("Image File Not Found!")

    else:
        results = model.predict(
            source=image_path,
            conf=CONFIDENCE,
            save=True,
            verbose=False
        )

        for result in results:
            if result.boxes is not None and len(result.boxes) > 0:
                for box in result.boxes:
                    class_id = int(box.cls[0])
                    object_name = model.names[class_id]
                    confidence = float(box.conf[0])

                    print(object_name, "-", round(confidence * 100, 2), "%")
            else:
                print("No Objects Detected!")

        print("Image Testing Completed!")

elif choice == "2":

    video_path = input("Enter Video Path: ")

    if not os.path.exists(video_path):
        print("Video File Not Found!")

    else:
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            print("Unable to open video!")

        else:
            while True:
                ret, frame = cap.read()

                if not ret:
                    break

                results = model.predict(
                    source=frame,
                    conf=CONFIDENCE,
                    verbose=False
                )

                output = results[0].plot()
                cv2.imshow("Video Object Detection", output)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            cap.release()
            cv2.destroyAllWindows()

            print("Video Testing Completed!")

elif choice == "3":

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Camera Not Found!")

    else:
        while True:
            ret, frame = cap.read()

            if not ret:
                print("Unable to read camera frame!")
                break

            results = model.predict(
                source=frame,
                conf=CONFIDENCE,
                verbose=False
            )

            output = results[0].plot()
            cv2.imshow("Real-Time Object Detection", output)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()

        print("Webcam Testing Completed!")

else:
    print("Invalid Choice!")