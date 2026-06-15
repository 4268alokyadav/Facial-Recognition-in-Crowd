

"""
Face recognition engine using MTCNN for detection and DeepFace for recognition.
"""

import cv2
import numpy as np
from mtcnn import MTCNN
from deepface import DeepFace
import logging
from PIL import Image
import io

logger = logging.getLogger(__name__)

class FaceRecognitionEngine:
    """
    Handles face detection and recognition using MTCNN and DeepFace.
    """
    
    def __init__(self, threshold=0.5):
        print("FaceRecognitionEngine initialized (Facenet512)")
        """
        Initialize the face recognition engine.
        
        Args:
            threshold: Distance threshold for face matching (lower = stricter)
        """
        self.threshold = threshold
        self.detector = MTCNN()
        self.model_name = 'Facenet512'  
        logger.info(f"Face Recognition Engine initialized with threshold: {threshold}")
    
    def detect_faces(self, frame):
        """
        Detect faces in a frame using MTCNN.
        """
        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            faces = self.detector.detect_faces(rgb_frame)
            logger.info(f"Detected {len(faces)} faces in frame")
            return faces
        except Exception as e:
            logger.error(f"Error detecting faces: {e}")
            return []
    
    def extract_embedding(self, image_path=None, frame=None):
        """
        Extract face embedding from an image or frame.
        """
        try:
            if image_path:
                embedding_objs = DeepFace.represent(
                    img_path=image_path,
                    model_name=self.model_name,
                    enforce_detection=True,
                    detector_backend='mtcnn'
                )
                if embedding_objs and len(embedding_objs) > 0:
                    return np.array(embedding_objs[0]['embedding'])
            
            elif frame is not None:
                print("🧠 Creating embedding for detected face region")
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(rgb_frame)
                buffer = io.BytesIO()
                pil_image.save(buffer, format='JPEG')
                buffer.seek(0)
                
                embedding_objs = DeepFace.represent(
                    img_path=np.array(pil_image),
                    model_name=self.model_name,
                    enforce_detection=False,
                    detector_backend='skip'
                )
                
                if embedding_objs and len(embedding_objs) > 0:
                    return np.array(embedding_objs[0]['embedding'])
            
            return None
            
        except Exception as e:
            logger.error(f" Error extracting embedding: {e}")
            return None
    
    def compare_faces(self, embedding1, embedding2):
        """
        Compare two face embeddings using cosine distance.
        """
        print("🔍 Comparing faces ...")
        try:
            if embedding1 is None or embedding2 is None:
                return float('inf')
            
            emb1 = np.array(embedding1)
            
            emb2 = np.array(embedding2)

            print(f"[DEBUG] Embedding1 shape: {emb1.shape}, Embedding2 shape: {emb2.shape}")
            
            cosine_sim = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
            distance = 1-cosine_sim
            print(f"{distance}  , {cosine_sim}========================================")
            return cosine_sim  
            
        except Exception as e:
            logger.error(f"❌ Error comparing faces: {e}")
            return float('inf')
    
    def recognize_face(self, frame, face_box, known_embeddings):
        """
        Recognize a face in a frame by comparing with known embeddings.
        """
        try:
            print("🔎 Recognizing face ...")
            x, y, w, h = face_box['box']
            padding = 20
            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(frame.shape[1], x + w + padding)
            y2 = min(frame.shape[0], y + h + padding)
            
            face_region = frame[y1:y2, x1:x2]
            if face_region.size == 0:
                return None, None
            
            face_embedding = self.extract_embedding(frame=face_region)
            if face_embedding is None:
                return None, None
            
            print(f"[DEBUG] Face embedding shape: {face_embedding.shape}")
            
            best_match = None
            min_distance = float('inf')
            
            for name, known_embedding in known_embeddings.items():
                print(f"[DEBUG] Comparing with {name}")
                distance = self.compare_faces(face_embedding, known_embedding)
                print(f"[DEBUG] Distance from {name}: {distance:.4f}")
                
                if distance > self.threshold:
                    min_distance = distance
                    best_match = name
            
            if min_distance >  self.threshold:
                print(f"Recognized as {best_match} (distance={min_distance:.3f})")
                return best_match, min_distance
            
            print(f"Unknown face (min distance={min_distance:.3f})")
            return None, None
            
        except Exception as e:
            logger.error(f"Error recognizing face: {e}")
            return None, None
    
    def draw_face_box(self, frame, face_box, name=None, confidence=None):
        """
        Draw bounding box and label on frame.
        """
        x, y, w, h = face_box['box']
        color = (0, 255, 0) if name else (0, 165, 255)
        
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        
        if name:
            label = f"{name}"
            if confidence is not None:
                label += f" ({confidence:.2f})"
        else:
            label = "Unknown"
        
        (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x, y - text_height - 10), (x + text_width, y), color, -1)
        cv2.putText(frame, label, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return frame
