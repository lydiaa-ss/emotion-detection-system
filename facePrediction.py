import joblib
import numpy as np
from skimage.feature import hog
from PIL import Image

# Load the pipeline
pipeline = joblib.load('emotion_classifier.pkl')

def predict_emotion(image_path):

    img = Image.open(image_path).convert('L') 
    img = img.resize((48, 48)) 
    
    #Extract HOG features (must match training parameters!)
    hog_features = hog(np.array(img),
                      orientations=8,
                      pixels_per_cell=(16, 16),
                      cells_per_block=(1, 1)
                     )
    
    #Scale features(svm requires scaling)
    scaled_features = pipeline['scaler'].transform([hog_features])
    
    #Predict
    pred_class = pipeline['svm'].predict(scaled_features)[0]
    probabilities = pipeline['svm'].predict_proba(scaled_features)[0]
    confidence = np.max(probabilities)
    
    return {
        'emotion': pipeline['classes'][pred_class],
        'confidence': confidence,
        'probabilities': dict(zip(pipeline['classes'], probabilities))
    }

