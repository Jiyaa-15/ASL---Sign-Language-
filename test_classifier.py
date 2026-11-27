import cv2
import pickle
import mediapipe as mp
import numpy as np

# Initialize Mediapipe Hands and Drawing utilities
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.3
)

# Load the model
model_dict = pickle.load(open(r'static\files\models\lda_model(unbalanced).pkl', 'rb'))
print(type(model_dict))
model = model_dict['model']
model_name = model_dict['model_name']

# Start video capture
cap = cv2.VideoCapture(0)

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to capture frame. Exiting...")
            break

        # Convert frame to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Process the frame with Mediapipe Hands
        results = hands.process(frame_rgb)

        if results.multi_hand_landmarks:
            landmarks = []
            for hand_landmarks in results.multi_hand_landmarks:
                # Draw landmarks on the hand
                mp_drawing.draw_landmarks(
                    frame, 
                    hand_landmarks, 
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style()
                )
                for landmark in hand_landmarks.landmark:
                    landmarks.append([landmark.x, landmark.y])
            
            # Convert landmarks to a numpy array and make predictions
            landmarks_array = np.array(landmarks).flatten().reshape(1, -1)
            prediction = model.predict(landmarks_array)
            predicted_text = f"Prediction: {str(prediction[0]).upper()}"
            print(predicted_text)

            # Display the predicted text on the frame
            cv2.putText(frame, predicted_text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
        else:
            print("No hand detected")
        
        # Display the frame
        cv2.imshow('ASL Translator', frame)

        # Break the loop on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
finally:
    # Release resources
    cap.release()
    cv2.destroyAllWindows()