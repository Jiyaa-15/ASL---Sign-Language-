# --- START OF FILE main.py ---

import os
import pickle
import base64
import io
import time
import logging
import json
from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO, emit
import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, UnidentifiedImageError
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,precision_score, recall_score, f1_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
import plotly
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
STATIC_FOLDER = os.path.join(BASE_DIR, 'static')
MODEL_DIR = os.path.join(STATIC_FOLDER, 'files', 'models')
DATASET_DIR = os.path.join(STATIC_FOLDER, 'files', 'datasets')
DEFAULT_MODEL_NAME = 'logistic_regression_model.pkl' # Example default, change if needed
NO_HAND_TIMEOUT = 2.0 # Seconds before clearing sequence if no hand detected
EXPECTED_LANDMARK_FEATURES = 42 # 21 landmarks * 2 coordinates (x, y)

for dir_path in [MODEL_DIR, DATASET_DIR]:
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)
app = Flask(__name__)
async_mode = None
try:
    async_mode = "eventlet"
except ImportError:
    from gevent import monkey
    monkey.patch_all()
    async_mode = "gevent"

# Setup Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
socketio_logger = logging.getLogger('socketio')
socketio_logger.setLevel(logging.INFO)
engineio_logger = logging.getLogger('engineio') # Separate logger for engineio
engineio_logger.setLevel(logging.INFO)
werkzeug_logger = logging.getLogger('werkzeug')
werkzeug_logger.setLevel(logging.WARNING) # Quieter web server logs

# Initialize SocketIO
socketio = SocketIO(app, logger=socketio_logger, engineio_logger=engineio_logger)
user_sessions = {} # Dictionary to store session data per SID

# --- MediaPipe Initialization ---
hands_instance = None
mp_hands = None
mediapipe_init_error = None
try:
    mp_hands = mp.solutions.hands
    hands_instance = mp_hands.Hands(
        static_image_mode=False, # Process streams/sequences of images
        max_num_hands=1,         # Process only the most prominent hand
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
except Exception as e:
    mediapipe_init_error = f"Failed to initialize MediaPipe Hands: {e}"


def get_session_data(sid):
    if sid not in user_sessions:
        user_sessions[sid] = {
            'model': None, 'model_name': None, 'sequence': [],
            'last_prediction': None, 'last_valid_prediction_time': time.time(),
            'last_activity_time': time.time(),
            'connect_time': time.time() # Add connection time for logging
        }
    else:
        user_sessions[sid]['last_activity_time'] = time.time() # Update activity time
    return user_sessions[sid]

def load_model(sid, model_name):
    session_data = get_session_data(sid)
    path = os.path.join(MODEL_DIR, model_name)

    if not os.path.isfile(path):
        return False, f"Model file '{model_name}' not found."

    try:
        with open(path, 'rb') as f:
            model_data = pickle.load(f)

        model_load_error = None # Track potential loading issues

        if isinstance(model_data, dict) and 'model' in model_data:
            actual_model = model_data.get('model')
            log_source = "dict key 'model'"

            if actual_model is None:
                model_load_error = "Model object within the dictionary is None."
            elif not hasattr(actual_model, 'predict'):
                model_load_error = "Loaded object does not have a 'predict' method."
            else:
                loaded_features = model_data.get('expected_features')
                if loaded_features is not None and loaded_features != EXPECTED_LANDMARK_FEATURES:
                    compatibility_warning = (f"Model '{model_name}' was trained expecting {loaded_features} features, "
                                             f"but current configuration uses {EXPECTED_LANDMARK_FEATURES}. Predictions might be inaccurate.")
                    # Return success but include warning in the message
                    session_data['model'] = actual_model
                    session_data['model_name'] = model_name
                    return True, f"Model '{model_name}' loaded. Warning: {compatibility_warning}"
                else:
                    session_data['model'] = actual_model
                    session_data['model_name'] = model_name
                    return True, f"Model '{model_name}' loaded successfully."

        else:
             actual_model = model_data
             log_source = "pickle file directly"

             if actual_model is None:
                 model_load_error = "Directly loaded pickle data is None."
             elif not hasattr(actual_model, 'predict'):
                 model_load_error = f"Directly loaded object from '{model_name}' does not have a 'predict' method."
             else:
                 session_data['model'] = actual_model
                 session_data['model_name'] = model_name
                 return True, f"Model '{model_name}' loaded (compatibility not verified)."

        if model_load_error:
            raise ValueError(model_load_error) # Raise error to be caught below

    except (pickle.UnpicklingError, AttributeError, EOFError, ValueError, TypeError) as e:
        error_msg = f"Error loading model '{model_name}': Invalid format, structure, or data - {e}"
        session_data['model'], session_data['model_name'] = None, None
        return False, f"Error loading model '{model_name}': Invalid file format or structure."
    except FileNotFoundError: # Should be caught earlier, but included for completeness
         return False, f"Model file '{model_name}' not found."
    except Exception as e:
        session_data['model'], session_data['model_name'] = None, None
        return False, f"Unexpected error loading model '{model_name}'."


def base64_to_cv2_image(base64_string):
    if not isinstance(base64_string, str):
        return None
    try:
        if ',' in base64_string:
            base64_string = base64_string.split(',', 1)[1]

        img_data = base64.b64decode(base64_string)
        if not img_data:
            return None

        pil_image = Image.open(io.BytesIO(img_data))

        if pil_image.mode in ('RGBA', 'LA'):
            background = Image.new('RGB', pil_image.size, (255, 255, 255))
            alpha_channel = pil_image.split()[-1]
            background.paste(pil_image, mask=alpha_channel)
            pil_image = background

        if pil_image.mode != 'RGB':
            pil_image = pil_image.convert('RGB')

        img_array = np.array(pil_image)

        cv2_image = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

        return cv2_image

    except base64.binascii.Error as e:
        return None
    except UnidentifiedImageError as e:
        return None
    except Exception as e:
        return None

def _process_image_get_landmarks(sid, image_b64, log_prefix=""):
    if hands_instance is None:
        return None

    frame = base64_to_cv2_image(image_b64)
    if frame is None:
        return None

    try:
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False
        results = hands_instance.process(frame_rgb)

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            landmarks = [coord for lm in hand_landmarks.landmark for coord in (lm.x, lm.y)]
            if len(landmarks) == EXPECTED_LANDMARK_FEATURES:
                return np.array(landmarks, dtype=np.float32).reshape(1, -1)
            else:
                 return None
        else:
            return None
    except Exception as e:
        return None

def predict_from_landmarks(sid, landmarks_array):
    session_data = get_session_data(sid)
    model = session_data.get('model')
    model_name = session_data.get('model_name', 'None')

    if model is None:
        return "No Model"

    if not isinstance(landmarks_array, np.ndarray) or landmarks_array.ndim != 2 or landmarks_array.shape[0] != 1 or landmarks_array.shape[1] != EXPECTED_LANDMARK_FEATURES:
        input_shape = landmarks_array.shape if isinstance(landmarks_array, np.ndarray) else type(landmarks_array)
        input_features = landmarks_array.shape[1] if isinstance(landmarks_array, np.ndarray) and landmarks_array.ndim == 2 else 'N/A'
        return "Input Error"

    try:
        prediction = model.predict(landmarks_array)
        predicted_char = str(prediction[0]).upper()
        return predicted_char
    except Exception as e:
        return "Predict Error"

def get_available_items(directory, extension):
    items = []
    if not os.path.isdir(directory):
        return []
    try:
        for f in os.listdir(directory):
            if f.endswith(extension) and os.path.isfile(os.path.join(directory, f)):
                items.append(f)
        return sorted(items)
    except Exception as e:
        return []

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/RTP')
def rtp():
    if mediapipe_init_error:
         return f"Server Error: Real-time processing is unavailable because MediaPipe failed to initialize. Details: {mediapipe_init_error}", 500
    model_files = get_available_items(MODEL_DIR, '.pkl')
    return render_template('real_time_processing.html', model_files=model_files)

@app.route('/ImageProcessing')
def image_processing():
    if mediapipe_init_error:
        return f"Server Error: Image processing is unavailable because MediaPipe failed to initialize. Details: {mediapipe_init_error}", 500
    model_files = get_available_items(MODEL_DIR, '.pkl')
    return render_template('image_processing.html', model_files=model_files)

@app.route('/train')
def train_page():
    datasets = get_available_items(DATASET_DIR, '.pkl')
    algorithms = list(ALGORITHM_IMPLEMENTATIONS.keys())
    try:
        relative_dataset_dir = os.path.relpath(DATASET_DIR, BASE_DIR)
    except ValueError:
        relative_dataset_dir = DATASET_DIR
    return render_template('train.html', datasets=datasets, algorithms=algorithms, DATASET_DIR=relative_dataset_dir)

@app.route('/compare')
def compare_page():
    datasets = get_available_items(DATASET_DIR, '.pkl')
    algorithms_display_names = {
        'random forest model': 'Random Forest',
        'logistic regression model': 'Logistic Regression',
        'naive bayes model': 'Naive Bayes',
        'decision tree model': 'Decision Tree',
        'lda model': 'LDA'
    }
    available_comparison_algos = {k: algorithms_display_names.get(k, k.title())
                                   for k in ALGORITHM_IMPLEMENTATIONS.keys()}

    try:
        relative_dataset_dir = os.path.relpath(DATASET_DIR, BASE_DIR)
    except ValueError:
        relative_dataset_dir = DATASET_DIR
    return render_template('compare_models.html',
                           datasets=datasets,
                           algorithms=available_comparison_algos,
                           DATASET_DIR=relative_dataset_dir)

ALGORITHM_IMPLEMENTATIONS = {
    'random forest model': (RandomForestClassifier, {'n_estimators': 100, 'random_state': 42, 'n_jobs': -1}),
    'logistic regression model': (LogisticRegression, {'max_iter': 2000, 'random_state': 42, 'solver': 'liblinear', 'C': 1.0}),
    'naive bayes model': (GaussianNB, {}),
    'decision tree model': (DecisionTreeClassifier, {'random_state': 42, 'max_depth': None, 'min_samples_split': 2}),
    'lda model': (LinearDiscriminantAnalysis, {'solver': 'svd'})
}

def load_data(file_path):
    try:
        if not os.path.isfile(file_path):
             raise FileNotFoundError(f"Dataset file not found at {file_path}")

        with open(file_path, 'rb') as file:
             data_dict = pickle.load(file)

        if not isinstance(data_dict, dict) or 'data' not in data_dict or 'label' not in data_dict:
             raise ValueError("Dataset pickle must be a dict with 'data' and 'label' keys.")

        data_samples = data_dict['data']
        labels = data_dict['label']

        if not isinstance(data_samples, list) or not isinstance(labels, list):
             raise ValueError("'data' and 'label' must be lists.")
        if len(data_samples) != len(labels):
            raise ValueError(f"Data ({len(data_samples)}) and labels ({len(labels)}) have different lengths.")
        if not data_samples:
            return np.empty((0, EXPECTED_LANDMARK_FEATURES), dtype=np.float32), np.empty((0,), dtype=object)

        try:
            first_sample_flat = np.asarray(data_samples[0], dtype=np.float32).flatten()
            dataset_feature_dim = len(first_sample_flat)

            if dataset_feature_dim != EXPECTED_LANDMARK_FEATURES:
                 raise ValueError(f"Dataset samples have {dataset_feature_dim} features, expected {EXPECTED_LANDMARK_FEATURES}.")

            data_features = np.array([np.asarray(sample, dtype=np.float32).flatten() for sample in data_samples])

        except (ValueError, TypeError, IndexError) as e:
            raise ValueError(f"Error processing dataset features: {e}. Check sample structure consistency ({EXPECTED_LANDMARK_FEATURES} landmarks).")

        labels_array = np.array(labels)

        return data_features, labels_array

    except FileNotFoundError as e:
        raise
    except (pickle.UnpicklingError, ValueError, TypeError, IndexError) as e:
        raise ValueError(f"Failed to load/parse dataset '{os.path.basename(file_path)}'. Check format ('data'/'label' keys, correct data types).") from e
    except Exception as e:
        raise RuntimeError(f"Unexpected error loading dataset '{os.path.basename(file_path)}'.") from e

def save_model(model_object, model_save_path, model_metadata):
    try:
        dict_to_save = model_metadata.copy()
        dict_to_save['model'] = model_object
        dict_to_save['save_timestamp'] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
        dict_to_save['expected_features'] = EXPECTED_LANDMARK_FEATURES # Store expectation

        os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
        with open(model_save_path, 'wb') as file:
             pickle.dump(dict_to_save, file, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception as e:
        raise IOError(f"Could not save model to '{os.path.basename(model_save_path)}'. Check permissions.")

def train_model(data, labels, model_instance, test_size=0.2):
    model_name = type(model_instance).__name__

    unique_labels, counts = np.unique(labels, return_counts=True)
    min_samples_per_class = np.min(counts) if len(counts) > 0 else 0

    # Default values for metrics if split is not possible
    accuracy, precision, recall, f1 = None, None, None, None
    train_count = data.shape[0]
    test_count = 0 # No test set if no split

    try:
        # Attempt stratified split first
        required_test_samples_per_class = 1 # Need at least 1 sample per class in the test set for stratification to work properly
        required_train_samples_per_class = 1 # Need at least 1 sample per class in the train set

        min_total_samples_for_split = max(required_train_samples_per_class + required_test_samples_per_class,
                                          int(np.ceil(required_test_samples_per_class / test_size)))

        if min_samples_per_class >= min_total_samples_for_split and len(unique_labels) > 1:
            start_time = time.time()
            x_train, x_test, y_train, y_test = train_test_split(
                data, labels,
                test_size=test_size,
                shuffle=True,
                stratify=labels, # Use stratification if possible
                random_state=42
            )
            train_count = x_train.shape[0]
            test_count = x_test.shape[0]

            # Scale data *after* splitting to prevent data leakage
            scaler=StandardScaler()
            x_train = scaler.fit_transform(x_train)
            x_test = scaler.transform(x_test)

            model_instance.fit(x_train, y_train)
            training_duration = time.time() - start_time
            y_pred = model_instance.predict(x_test)

            # Calculate metrics on the test set
            accuracy = accuracy_score(y_test, y_pred) # Calculate standard accuracy first
            # Check if we need balanced accuracy
            if len(unique_labels) > 2 and len(np.unique(y_test)) > 1: # Check for multi-class and more than 1 class in test
                 try:
                     # Use balanced accuracy if appropriate and possible
                     from sklearn.metrics import balanced_accuracy_score
                     accuracy = balanced_accuracy_score(y_test, y_pred)
                 except Exception:
                     # Fallback to standard accuracy if balanced_accuracy_score fails
                     accuracy = accuracy_score(y_test, y_pred)

            # Use weighted average for precision, recall, f1 for multi-class/imbalanced data
            precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
            recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

            # Return metrics along with other results
            return model_instance, accuracy, training_duration, train_count, test_count, precision, recall, f1

        else:
            # Not enough samples or only one class for stratified split, train on full dataset
            # No test metrics calculable in this case
            start_time = time.time()
            # Optionally scale the full dataset if training algorithms benefit from it
            scaler=StandardScaler()
            data_scaled = scaler.fit_transform(data)
            model_instance.fit(data_scaled, labels)
            training_duration = time.time() - start_time
            # Metrics remain None, test_count is 0
            return model_instance, accuracy, training_duration, train_count, test_count, precision, recall, f1 # Return None for metrics


    except Exception as e:
        # Catch any error during split, scaling, training, or evaluation
        raise RuntimeError(f"Error during model training or evaluation for {model_name}: {e}") from e

def _train_and_save_wrapper(model_class, model_params, model_metadata, data, labels, model_path):
    try:
        model_instance = model_class(**model_params)
        trained_model, accuracy, duration, train_count, test_count = train_model(
            data, labels, model_instance
        )

        if accuracy is None:
            accuracy_value = None # Represent missing accuracy as None
        else:
            accuracy_value = accuracy

        model_metadata['accuracy'] = accuracy_value # Store None if not calculable
        model_metadata['training_duration_sec'] = duration
        model_metadata['train_sample_count'] = train_count
        model_metadata['test_sample_count'] = test_count
        model_metadata['dataset_used'] = model_metadata.get('dataset_filename', 'Unknown')
        model_metadata['training_timestamp'] = time.time() # Add timestamp of training completion

        save_model(trained_model, model_path, model_metadata)
        return accuracy_value, duration, train_count, test_count

    except (ValueError, RuntimeError, TypeError, IOError) as e:
         model_name = model_metadata.get('model_name', 'Unknown Model')
         raise e
    except Exception as e:
         model_name = model_metadata.get('model_name', 'Unknown Model')
         raise RuntimeError(f"Unexpected failure during training/saving process for {model_name}.") from e

def random_forest_model_train_save(data, labels, model_path, dataset_filename):
    algo_key = 'random forest model'
    model_class, params = ALGORITHM_IMPLEMENTATIONS[algo_key]
    metadata = {'model_name': 'Random Forest Classifier', 'algorithm_key': algo_key, 'hyperparameters': params, 'dataset_filename': dataset_filename}
    return _train_and_save_wrapper(model_class, params, metadata, data, labels, model_path)

def logistic_regression_model_train_save(data, labels, model_path, dataset_filename):
    algo_key = 'logistic regression model'
    model_class, params = ALGORITHM_IMPLEMENTATIONS[algo_key]
    metadata = {'model_name': 'Logistic Regression', 'algorithm_key': algo_key, 'hyperparameters': params, 'dataset_filename': dataset_filename}
    return _train_and_save_wrapper(model_class, params, metadata, data, labels, model_path)

def naive_bayes_model_train_save(data, labels, model_path, dataset_filename):
    algo_key = 'naive bayes model'
    model_class, params = ALGORITHM_IMPLEMENTATIONS[algo_key]
    metadata = {'model_name': 'Gaussian Naive Bayes', 'algorithm_key': algo_key, 'hyperparameters': params, 'dataset_filename': dataset_filename}
    return _train_and_save_wrapper(model_class, params, metadata, data, labels, model_path)

def decision_tree_model_train_save(data, labels, model_path, dataset_filename):
    algo_key = 'decision tree model'
    model_class, params = ALGORITHM_IMPLEMENTATIONS[algo_key]
    metadata = {'model_name': 'Decision Tree Classifier', 'algorithm_key': algo_key, 'hyperparameters': params, 'dataset_filename': dataset_filename}
    return _train_and_save_wrapper(model_class, params, metadata, data, labels, model_path)

def lda_model_train_save(data, labels, model_path, dataset_filename):
    algo_key = 'lda model'
    model_class, params = ALGORITHM_IMPLEMENTATIONS[algo_key]
    metadata = {'model_name': 'Linear Discriminant Analysis (LDA)', 'algorithm_key': algo_key, 'hyperparameters': params, 'dataset_filename': dataset_filename}
    return _train_and_save_wrapper(model_class, params, metadata, data, labels, model_path)

# Route to Handle Training Request from train.html
@app.route('/train_model', methods=['POST'])
def handle_train_model():
    if not request.is_json:
        return jsonify({'message': 'Request content type must be application/json.'}), 415

    data = request.get_json()
    dataset_filename = data.get('dataset')
    algorithm_key = data.get('algorithm')
    new_model_name_base = data.get('model-name')

    errors = {}
    if not dataset_filename: errors['dataset'] = 'Dataset required.'
    if not algorithm_key: errors['algorithm'] = 'Algorithm required.'
    if not new_model_name_base:
        errors['model-name'] = 'Model name required.'
    else:
        sanitized_model_name = "".join(c for c in new_model_name_base if c.isalnum() or c in ['_', '-']).strip()
        if not sanitized_model_name:
            errors['model-name'] = 'Invalid chars in model name (use letters, numbers, _, -).'
        elif len(sanitized_model_name) > 50:
             errors['model-name'] = 'Model name too long (max 50).'
        else:
            new_model_name_base = sanitized_model_name

    if errors:
        return jsonify({'message': "Validation failed: " + "; ".join(errors.values())}), 400

    model_filename = f"{new_model_name_base}.pkl"
    dataset_path = os.path.join(DATASET_DIR, dataset_filename)
    model_path = os.path.join(MODEL_DIR, model_filename)

    if os.path.exists(model_path):
        return jsonify({'message': f"Model file '{model_filename}' already exists. Choose a different name."}), 409 # Conflict


    try:
        data_features, labels = load_data(dataset_path)
        training_functions = {
            'random forest model': random_forest_model_train_save,
            'logistic regression model': logistic_regression_model_train_save,
            'naive bayes model': naive_bayes_model_train_save,
            'decision tree model': decision_tree_model_train_save,
            'lda model': lda_model_train_save
        }
        if algorithm_key not in training_functions:
            raise ValueError(f"Invalid algorithm specified: {algorithm_key}")

        train_func = training_functions[algorithm_key]
        accuracy, duration, train_count, test_count = train_func(data_features, labels, model_path, dataset_filename)

        dist_plot_json = generate_label_distribution_plotly_json(labels, dataset_filename)
        split_plot_json = generate_data_split_plotly_json(train_count, test_count, dataset_filename) if test_count > 0 else None

        if accuracy is None: # Trained on full dataset
            accuracy_display = "N/A (Trained on full dataset)"
        else:
            accuracy_display = f"{accuracy*100:.2f}%"

        success_message = f"Model '{model_filename}' trained successfully using '{algorithm_key}'. Accuracy: {accuracy_display}"

        response_data = {
            'message': success_message,
            'accuracy': accuracy, # Send the raw value (or None) for JS
            'training_time': duration,
            'distribution_plot_json': dist_plot_json,
            'data_split_plot_json': split_plot_json
        }
        return jsonify(response_data), 200

    except FileNotFoundError as e:
        err_msg = f"Dataset file '{dataset_filename}' not found."
        return jsonify({'message': err_msg}), 404
    except ValueError as e:
        err_msg = f"Data or Config Error: {e}"
        return jsonify({'message': err_msg}), 400
    except RuntimeError as e:
        err_msg = f"Model Training Error: {e}"
        return jsonify({'message': err_msg}), 500
    except IOError as e:
        err_msg = f"Model Saving Failed: {e}"
        return jsonify({'message': "Failed to save model. Check server permissions/disk space."}), 500
    except Exception as e:
        err_msg = "Unexpected server error during training."
        return jsonify({'message': "Unexpected server error. Check logs."}), 500

def generate_label_distribution_plotly_json(labels, dataset_name):
    if labels is None or len(labels) == 0:
        return None
    try:
        label_series = pd.Series(labels)
        label_counts = label_series.value_counts()
        labels_sorted = label_counts.index.tolist()
        counts = label_counts.values.tolist()

        fig = go.Figure(go.Bar(
            x=labels_sorted,
            y=counts,
            marker_color='rgba(44, 160, 44, 0.8)',  # Green color
            text=[f'{c}' for c in counts],
            textposition='auto',
            hoverinfo='x+y',
            hovertemplate='Label: %{x}<br>Count: %{y}<extra></extra>',
        ))
        fig.update_layout(
            title=f'Label Distribution: {os.path.basename(dataset_name)}',
            xaxis_title='ASL Sign (Label)',
            yaxis_title='Number of Samples (Frequency)',
            template="plotly_white",
            margin=dict(l=50, r=20, t=60, b=40),
            uniformtext_minsize=8, uniformtext_mode='hide',
            xaxis=dict(tickmode='linear', tick0=0, dtick=1),  # Uniform width for bars
        )
        return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
    except Exception as e:
        return None

def generate_data_split_plotly_json(train_count, test_count, dataset_name):
    """Creates Plotly JSON for a bar chart of Train vs Test split counts."""
    if train_count is None or test_count is None or (train_count == 0 and test_count == 0):
        return None
    try:
        labels_cat = ['Training Set', 'Test Set']
        counts = [train_count, test_count]
        total = sum(counts)
        percentages = [(c / total * 100) if total > 0 else 0 for c in counts]

        fig = go.Figure(go.Bar(
            x=labels_cat,
            y=counts,
            marker_color=['rgba(44, 160, 44, 0.8)', 'rgba(255, 127, 14, 0.8)'],
            text=[f'{p:.1f}% ({c})' for p, c in zip(percentages, counts)],
            textposition='auto',
            hoverinfo='y+text',
            hovertemplate='%{label}<br>Count: %{y}<extra></extra>',
        ))
        fig.update_layout(
            title=f'Data Split (Train/Test): {os.path.basename(dataset_name)}',
            xaxis_title='Dataset Split',
            yaxis_title='Number of Samples',
            template="plotly_white",
            margin=dict(l=50, r=20, t=60, b=40),
            uniformtext_minsize=8, uniformtext_mode='hide'
        )
        return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
    except Exception as e:
        return None

def generate_accuracy_comparison_plotly_json(results_list, dataset_name):
    if not results_list:
        return None
    try:
        valid_results = [r for r in results_list if r.get('accuracy') is not None]
        if not valid_results:
             return None

        valid_results.sort(key=lambda x: x.get('accuracy', -1), reverse=True) # Sort best first

        model_names = [r.get('model_name', r.get('algorithm_key', 'Unknown')) for r in valid_results]
        accuracies = [r['accuracy'] * 100 for r in valid_results] # Convert to percentage

        colors = ['rgba(44, 160, 44, 0.8)' if acc >= 80 else # Green
                  'rgba(255, 193, 7, 0.8)' if acc >= 60 else # Yellow
                  'rgba(220, 53, 69, 0.8)' for acc in accuracies] # Red

        fig = go.Figure(go.Bar(
            x=model_names,
            y=accuracies,
            marker_color=colors,
            text=[f'{acc:.2f}%' for acc in accuracies],
            textposition='auto',
            hoverinfo='y',
            hovertemplate='Model: %{x}<br>Accuracy: %{y:.2f}%<extra></extra>',
        ))
        fig.update_layout(
            title=f'Model Accuracy Comparison: {os.path.basename(dataset_name)}',
            xaxis_title='Model Algorithm',
            yaxis_title='Test Accuracy (%)',
            yaxis_range=[0, 105], # Ensure y-axis goes slightly above 100
            template="plotly_white",
            margin=dict(l=50, r=20, t=60, b=min(150, max(80, len(model_names)*15 ))), # Dynamic bottom margin
            xaxis={'categoryorder': 'total descending'}, # Order bars by accuracy
            uniformtext_minsize=8, uniformtext_mode='hide'
        )
        return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
    except Exception as e:
        return None

def generate_time_comparison_plotly_json(results_list, dataset_name):
    if not results_list:
        return None
    try:
        valid_results = [r for r in results_list if r.get('training_time') is not None]
        if not valid_results:
             return None

        valid_results.sort(key=lambda x: x.get('training_time', float('inf'))) # Sort fastest first

        model_names = [r.get('model_name', r.get('algorithm_key', 'Unknown')) for r in valid_results]
        times = [r['training_time'] for r in valid_results]

        fig = go.Figure(go.Bar(
            x=model_names,
            y=times,
            marker_color='rgba(23, 162, 184, 0.8)', # Info blue color
            text=[f'{t:.3f}s' for t in times],
            textposition='auto',
            hoverinfo='y',
            hovertemplate='Model: %{x}<br>Time: %{y:.3f} sec<extra></extra>',
        ))
        fig.update_layout(
            title=f'Model Training Time Comparison: {os.path.basename(dataset_name)}',
            xaxis_title='Model Algorithm',
            yaxis_title='Training Time (seconds)',
            template="plotly_white",
            margin=dict(l=50, r=20, t=60, b=min(150, max(80, len(model_names)*15 ))), # Dynamic bottom margin
            xaxis={'categoryorder': 'total ascending'}, # Order bars by time
            uniformtext_minsize=8, uniformtext_mode='hide'
        )
        return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
    except Exception as e:
        return None


# --- Route to Handle Comparison Request from compare_models.html ---
@app.route('/compare_models_run', methods=['POST'])
def handle_compare_models():
    if not request.is_json:
        return jsonify({'message': 'Request must be application/json.'}), 415

    data = request.get_json()
    dataset_filename = data.get('dataset')
    algorithm_keys = data.get('algorithms')

    if not dataset_filename: return jsonify({'message': 'Missing parameter: dataset.'}), 400
    if not algorithm_keys or not isinstance(algorithm_keys, list) or not algorithm_keys:
         return jsonify({'message': 'Missing/empty parameter: algorithms (list required).'}), 400

    dataset_path = os.path.join(DATASET_DIR, dataset_filename)

    results_list = []
    warnings_list = []
    first_successful_split = {'train_count': None, 'test_count': None} # To generate split chart

    try:
        data_features, labels = load_data(dataset_path)

        if data_features.shape[1] != EXPECTED_LANDMARK_FEATURES:
             warn_msg = (f"Warning: Dataset '{dataset_filename}' has {data_features.shape[1]} features, "
                         f"config expects {EXPECTED_LANDMARK_FEATURES}. Results might be affected.")
             warnings_list.append(warn_msg)

        for algo_key in algorithm_keys:
            if algo_key not in ALGORITHM_IMPLEMENTATIONS:
                msg = f"Algorithm key '{algo_key}' not recognized/skipped."
                warnings_list.append(msg)
                continue

            model_class, model_params = ALGORITHM_IMPLEMENTATIONS[algo_key]
            model_display_names = { # Duplicated from /compare route - refactor possibility
                'random forest model': 'Random Forest', 'logistic regression model': 'Logistic Regression',
                'naive bayes model': 'Naive Bayes',
                'decision tree model': 'Decision Tree', 'lda model': 'LDA'
            }
            model_display_name = model_display_names.get(algo_key, model_class.__name__)

            try:
                model_instance = model_class(**model_params)
                try:
                    # Capture all returned metrics
                    _, accuracy, training_duration, train_count, test_count, precision, recall, f1 = train_model(
                        data_features, labels, model_instance
                    )

                    # Append all metrics to the results list
                    results_list.append({
                        'algorithm_key': algo_key,
                        'model_name': model_display_name,
                        'accuracy': accuracy,
                        'precision': precision,
                        'recall': recall,
                        'f1_score': f1,
                        'training_time': training_duration,
                        'train_count': train_count,
                        'test_count': test_count
                    })

                    # Store split info from first successful run for the chart
                    if test_count > 0 and first_successful_split['test_count'] is None :
                        first_successful_split['train_count'] = train_count
                        first_successful_split['test_count'] = test_count

                except Exception as e:
                    # If training/evaluation fails for this model
                    warnings_list.append(f"Error training/evaluating '{model_display_name}': {e}")
                    results_list.append({
                        'algorithm_key': algo_key,
                        'model_name': model_display_name,
                        'accuracy': None,
                        'precision': None, # Ensure these are None on failure
                        'recall': None,
                        'f1_score': None,
                        'training_time': None,
                        'train_count': None,
                        'test_count': None
                    })

            except (ValueError, RuntimeError, TypeError) as train_err:
                # If model initialization fails
                err_msg = f"Failed to initialize or train '{model_display_name}': {train_err}"
                warnings_list.append(err_msg)
                results_list.append({
                    'algorithm_key': algo_key,
                    'model_name': model_display_name,
                    'accuracy': None,
                    'precision': None, # Ensure these are None on failure
                    'recall': None,
                    'f1_score': None,
                    'training_time': None,
                    'train_count': None,
                    'test_count': None
                })


        # Generate plots JSONs (these functions don't need the new metrics)
        accuracy_comp_json = generate_accuracy_comparison_plotly_json(results_list, dataset_filename)
        time_comp_json = generate_time_comparison_plotly_json(results_list, dataset_filename)
        dist_plot_json = generate_label_distribution_plotly_json(labels, dataset_filename)

        if first_successful_split['test_count'] is not None and first_successful_split['test_count'] > 0:
            split_plot_json = generate_data_split_plotly_json(
                first_successful_split['train_count'],
                first_successful_split['test_count'],
                dataset_filename)
        else:
            split_plot_json = None
            warnings_list.append("Data split chart could not be generated (likely due to small class sizes preventing a test split).")


        return jsonify({
            'results': results_list,
            'warnings': warnings_list,
            'accuracy_comparison_plot_json': accuracy_comp_json,
            'time_comparison_plot_json': time_comp_json,
            'distribution_plot_json': dist_plot_json,
            'data_split_plot_json': split_plot_json
        }), 200

    except FileNotFoundError:
        err_msg = f"Dataset file '{dataset_filename}' not found."
        return jsonify({'message': err_msg}), 404
    except (ValueError, RuntimeError, TypeError) as load_err:
        err_msg = f"Error processing dataset '{dataset_filename}': {load_err}"
        return jsonify({'message': err_msg}), 400
    except Exception as e:
        err_msg = "Unexpected server error during comparison."
        # Log the full traceback server-side for debugging
        import traceback
        app.logger.error(f"Unexpected error in handle_compare_models: {e}\n{traceback.format_exc()}")
        return jsonify({'message': err_msg}), 500
    
@socketio.on('connect')
def handle_connect():
    sid = request.sid
    session_data = get_session_data(sid)
    current_model_name = session_data.get('model_name')
    status_msg = "Connected."
    loaded_ok = False
    model_info_for_emit = None

    if not current_model_name:
        available_models = get_available_items(MODEL_DIR, '.pkl')
        model_to_load = None
        if DEFAULT_MODEL_NAME in available_models: model_to_load = DEFAULT_MODEL_NAME
        elif available_models: model_to_load = available_models[0]

        if model_to_load:
            loaded_ok, load_msg = load_model(sid, model_to_load)
            model_info_for_emit = session_data.get('model_name')
            if loaded_ok:
                status_msg = f"Connected. Auto-loaded: '{model_info_for_emit}'"
                if "Warning:" in load_msg: status_msg += f" ({load_msg.split('Warning: ')[1]})"
            else:
                status_msg = f"Connected. Auto-load failed for '{model_to_load}'. {load_msg}"
        else:
            status_msg = "Connected. No models found. Please train a model."
            model_info_for_emit = None
    else:
        status_msg = f"Reconnected. Using model: '{current_model_name}'"
        model_info_for_emit = current_model_name
        loaded_ok = True

    emit('status_update', {'message': status_msg, 'current_model': model_info_for_emit})
    emit('prediction_result', {'prediction': 'None', 'sequence': 'None', 'current_model': model_info_for_emit})


@socketio.on('disconnect')
def handle_disconnect():
    sid = request.sid
    if sid in user_sessions:
        start_time = user_sessions[sid].get('connect_time', time.time())
        duration = time.time() - start_time
        del user_sessions[sid]
    else:
        pass

@socketio.on('select_model')
def handle_select_model(data):
    sid = request.sid
    session_data = get_session_data(sid)
    new_model_name = data.get('model_name')
    current_model_name = session_data.get('model_name')

    if not new_model_name:
        emit('status_update', {'message': "Invalid model select (no name).", 'current_model': current_model_name})
        return

    available_models = get_available_items(MODEL_DIR, '.pkl')
    if new_model_name not in available_models:
        emit('status_update', {'message': f"Model '{new_model_name}' not found.", 'current_model': current_model_name})
        return

    loaded_ok, load_msg = load_model(sid, new_model_name)
    updated_model_name = session_data.get('model_name') # Refresh after load attempt

    if loaded_ok:
        session_data['sequence'] = []
        session_data['last_prediction'] = None
        session_data['last_valid_prediction_time'] = time.time()
        emit('status_update', {'message': load_msg, 'current_model': updated_model_name})
        emit('prediction_result', {'prediction': 'None', 'sequence': 'None', 'current_model': updated_model_name})
    else:
        session_data['model_name'] = current_model_name
        emit('status_update', {'message': f"Error loading '{new_model_name}': {load_msg}. Keeping: {current_model_name or 'None'}.", 'current_model': current_model_name})


@socketio.on('process_frame')
def handle_process_frame(data):
    sid = request.sid
    session_data = get_session_data(sid)
    current_model_name = session_data.get('model_name')
    log_prefix = "RTP:"

    if mediapipe_init_error:
        if time.time() - session_data.get('last_mediapipe_error_log_time', 0) > 60:
             session_data['last_mediapipe_error_log_time'] = time.time()
             emit('status_update', {'message': 'Error: Processing disabled (MediaPipe init failed).', 'current_model': current_model_name}) # Inform client
        return

    image_b64 = data.get('image')
    if not image_b64: return # Ignore empty

    current_sequence_str = ''.join(session_data.get('sequence', [])) or 'None'
    if not current_model_name:
         if session_data.get('last_emitted_status') != 'No Model':
             emit('prediction_result', {'prediction': 'No Model', 'sequence': current_sequence_str, 'current_model': None})
             session_data['last_emitted_status'] = 'No Model'
         return

    landmarks_array = _process_image_get_landmarks(sid, image_b64, log_prefix=log_prefix)
    predicted_char = "No Hand" if landmarks_array is None else predict_from_landmarks(sid, landmarks_array)
    if predicted_char in ["Input Error", "Predict Error"]: predicted_char = "Error"

    now = time.time()
    last_prediction = session_data.get('last_prediction')
    sequence = session_data.get('sequence', [])
    is_valid_sign = predicted_char not in ["None", "No Hand", "Error", "No Model"]

    if is_valid_sign:
        if predicted_char != last_prediction:
            sequence.append(predicted_char)
            session_data['last_prediction'] = predicted_char
        session_data['last_valid_prediction_time'] = now
    else:
        last_valid_time = session_data.get('last_valid_prediction_time', now)
        if (now - last_valid_time > NO_HAND_TIMEOUT) and sequence:
            sequence = []
            session_data['last_prediction'] = None
            session_data['last_valid_prediction_time'] = now
        elif not sequence : # If sequence is empty, update timestamp regardless to avoid rapid clearing checks
             session_data['last_valid_prediction_time'] = now


    session_data['sequence'] = sequence
    updated_sequence_str = ''.join(sequence) if sequence else 'None'
    session_data['last_emitted_status'] = predicted_char

    emit('prediction_result', {
        'prediction': predicted_char,
        'sequence': updated_sequence_str,
        'current_model': current_model_name
    })


@socketio.on('clear_sequence')
def handle_clear_sequence():
    sid = request.sid
    session_data = get_session_data(sid)
    session_data['sequence'] = []
    session_data['last_prediction'] = None
    session_data['last_valid_prediction_time'] = time.time()
    emit('prediction_result', {
        'prediction': 'None', 'sequence': 'None',
        'current_model': session_data.get('model_name')
    })
    emit('status_update', {'message': 'Sequence cleared.', 'current_model': session_data.get('model_name')})


@socketio.on('process_image')
def handle_process_image(data):
    sid = request.sid
    session_data = get_session_data(sid)
    current_model_name = session_data.get('model_name')
    log_prefix = "IMG:"

    if mediapipe_init_error:
        emit('prediction_result', {
            'imageIndex': data.get('imageIndex', -1),
            'originalIndex': data.get('originalIndex', -1),
            'prediction': 'Processing Error', # Generic processing error
            'current_model': current_model_name
        })
        return

    image_unique_id = data.get('imageIndex')
    original_file_index = data.get('originalIndex')
    image_b64 = data.get('image')

    if image_unique_id is None or original_file_index is None or not isinstance(image_b64, str) or not image_b64:
        emit('prediction_result', {
            'imageIndex': image_unique_id if image_unique_id is not None else -1,
            'originalIndex': original_file_index if original_file_index is not None else -1,
            'prediction': 'Bad Request',
            'current_model': current_model_name
        })
        return

    if not current_model_name:
        emit('prediction_result', {
            'imageIndex': image_unique_id, 'originalIndex': original_file_index,
            'prediction': 'No Model', 'current_model': None
        })
        return

    landmarks_array = _process_image_get_landmarks(sid, image_b64, log_prefix=log_prefix)

    predicted_char = "No Hand"
    if landmarks_array is not None:
        predicted_char = predict_from_landmarks(sid, landmarks_array)
    elif landmarks_array is None and mediapipe_init_error: # Catch case where landmarks failed specifically due to mediapipe issue
         predicted_char = "Processing Error"


    emit('prediction_result', {
        'imageIndex': image_unique_id,
        'originalIndex': original_file_index,
        'prediction': predicted_char,
        'current_model': current_model_name
    })


if __name__ == '__main__':
    socketio.run(app, debug=False, host='0.0.0.0', port=5001)