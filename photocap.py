import cv2
from flask import Response


camera = cv2.VideoCapture(0)

def generate_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break
        else:
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

def capture():
    success, frame = camera.read()
    if success:
        cv2.imwrite("static/photo.jpg", frame) # Save photo ,Flask serves static files allows it to be used by HTML templates
        return "Photo saved!"
    return "Failed to capture."