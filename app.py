from flask import Flask, render_template
from photocap import video_feed, capture 
from facePrediction import predict_emotion
import os
app = Flask(__name__)


@app.route('/')
def index():
    return render_template('index.html') 


@app.route('/start')
def start():
    return render_template('start.html')  



@app.route('/cam')
def vid():
    return video_feed()


@app.route('/capture', methods=['GET', 'POST'])
def cap():
    if capture():
        return "Photo captured successfully!"
    return "Failed to capture photo", 400

@app.route('/result', methods=['GET', 'POST'])
def results():
    result = None
    if os.path.exists('static/photo.jpg'):
        try:
            result = predict_emotion('static/photo.jpg')
        except Exception as e:
            result = {'error': str(e)}
    return render_template('EmotionAnalysis.html', result=result)


if __name__ == '__main__':
    app.run(debug=True)