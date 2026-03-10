import numpy as np
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module='face_recognition_models')
import face_recognition
import cv2
from datetime import datetime
video_capture = cv2.VideoCapture(0)

  # Load the known images
image1 = face_recognition.load_image_file("files/img-1.jpg")
image2 = face_recognition.load_image_file("files/img-2.jpg")
image3 = face_recognition.load_image_file("files/img-3.jpg")
image4 = face_recognition.load_image_file("files/img-4.jpg")
image5 = face_recognition.load_image_file("files/img-5.jpg")

  # Encode the faces
known_encoding = face_recognition.face_encodings(image1)[0]
known_encoding2 = face_recognition.face_encodings(image2)[0]
known_encoding3 = face_recognition.face_encodings(image3)[0]
known_encoding4 = face_recognition.face_encodings(image4)[0]
known_encoding5 = face_recognition.face_encodings(image5)[0]

  # Store encodings and names
Known_face_encoding = [known_encoding, known_encoding2, known_encoding3, known_encoding4, known_encoding5]
Known_face_name = [{"name": "Saquib Ali", "age": 21, "Contact no": "8858600828"},
                   {"name": "Ayan ahmad", "age": 18, "Contact no": "8858609765"},
                   {"name": "Ayan Khan", "age": 17, "Contact no": "8847648764"},
                   {"name": "Sarvesh Pandey", "age": 20, "Contact no": "884768764"},
                   {"name": "Abdus sabur", "age": 23, "Contact no": "88476876664"}]

# face_locations = []
# face_encodings = []
# face_names = []

def run_task():
    face_locations = []
    face_encodings = []
    face_names = []
    while True: 
      ret, frame = video_capture.read()
      if not ret:
        print("Camera not capturing, exiting...")
        break

      small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
      rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    
      face_locations = face_recognition.face_locations(rgb_small_frame)
      face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

      face_names = []
      for face_encoding in face_encodings:
        matches = face_recognition.compare_faces(Known_face_encoding, face_encoding)
        face_distance = face_recognition.face_distance(Known_face_encoding, face_encoding)
        best_match_index = np.argmin(face_distance)

        name = "Unknown"
        if matches[best_match_index]:
            name = Known_face_name[best_match_index]
            face_names.append(name)
        # print(f"✅ Detected: 😊{name} at {datetime.now().strftime('%H:%M:%S')}")
            video_capture.release()
            cv2.destroyAllWindows()
            return name
        else : 
           return "Error !"

      cv2.imshow("Face Verification", frame)

  
      if cv2.waitKey(1) & 0xFF == ord('q'):
         video_capture.release()
         cv2.destroyAllWindows()
         break
      

    # return name




# video_capture.release()
# cv2.destroyAllWindows()