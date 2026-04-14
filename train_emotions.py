"""
Train a custom Support Vector Machine (SVM) Classifier
Builds an emotion model based entirely on your facial landmarks geometry.
"""

import os
import cv2
import dlib
import math
import numpy as np
import pickle
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import face_recognition_models

def get_landmark_features(shape):
    """
    Extracts geometric scale-invariant features from the 68 face landmarks.
    Centers around the nose tip, and scales relative to distance between eyes.
    """
    # Nose tip (Point 30) acts as coordinates (0, 0)
    nose = np.array([shape.part(30).x, shape.part(30).y])
    
    # Outer corners of eyes (Point 36 and 45) used for scale reference
    left_eye = np.array([shape.part(36).x, shape.part(36).y])
    right_eye = np.array([shape.part(45).x, shape.part(45).y])
    scale_dist = np.linalg.norm(left_eye - right_eye)
    if scale_dist == 0: scale_dist = 1.0
    
    features = []
    for i in range(68):
        pt = np.array([shape.part(i).x, shape.part(i).y])
        # Translate and scale
        norm_pt = (pt - nose) / scale_dist
        features.extend([norm_pt[0], norm_pt[1]])
        
    return features

if __name__ == "__main__":
    print("Loading facial models...")
    face_detector = dlib.get_frontal_face_detector()
    predictor_model = face_recognition_models.pose_predictor_model_location()
    pose_predictor_68_point = dlib.shape_predictor(predictor_model)

    base_dir = "emotions_dataset"
    emotions = ["neutral", "happy", "sad", "angry"]
    
    X = []
    y = []

    print("Extracting geometric features from the dataset...")
    for emotion_idx, emotion in enumerate(emotions):
        folder_path = os.path.join(base_dir, emotion)
        if not os.path.exists(folder_path):
            continue
            
        for filename in os.listdir(folder_path):
            if not filename.endswith(".jpg"): continue
            
            img_path = os.path.join(folder_path, filename)
            img = cv2.imread(img_path)
            if img is None: continue
            
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = face_detector(gray, 0)
            
            if len(faces) == 1: # Only train on images with unambiguous faces
                shape = pose_predictor_68_point(gray, faces[0])
                features = get_landmark_features(shape)
                X.append(features)
                y.append(emotion)
                
    if len(X) == 0:
        print("ERROR: No face features found in your dataset. Make sure you took the photos.")
        exit(1)
        
    print(f"Extracted {len(X)} valid face feature vectors.")
    print("Training the SVM emotion classifier...")
    
    # Create an SVM pipeline with scaling
    clf = make_pipeline(StandardScaler(), SVC(kernel='rbf', C=10, probability=True))
    clf.fit(X, y)
    
    accuracy = clf.score(X, y)
    print(f"Model Training complete. Training accuracy: {accuracy*100:.2f}%")
    
    # Save the model
    with open("emotion_model.pkl", "wb") as f:
        pickle.dump(clf, f)
        
    print("Model saved to emotion_model.pkl successfully!")
