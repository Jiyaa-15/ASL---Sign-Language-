import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
import pandas as pd
from sklearn.svm import SVC
from xgboost import XGBClassifier
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import LabelEncoder

def load_data(file_path):
    """Load dataset from a pickle file."""
    with open(file_path, 'rb') as file:
        data_dict = pickle.load(file)
    data = np.asarray(data_dict['data']).reshape(len(data_dict['data']), -1)
    labels = np.asarray(data_dict['label'])
    df = pd.DataFrame(data, columns=[f'feature_{i}' for i in range(data.shape[1])])
    df['label'] = labels
    print(df.head())
    print(f"Data shape: {data.shape}")
    print(df['label'].value_counts())
    return data, labels


def save_model(model, model_path, model_dict):
    """Save the trained model to a file."""
    with open(model_path, 'wb') as file:
        model_dict['model'] = model
        pickle.dump(model_dict, file)


def train_model(data, labels, model, test_size=0.2):
    """Train the model and evaluate its accuracy."""
    x_train, x_test, y_train, y_test = train_test_split(
        data, labels, test_size=test_size,
        shuffle=True, stratify=labels
    )
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    return model, accuracy


def random_forest_model(data, labels, model_path):
    """Train and save a Random Forest model."""
    model_dict = {'model_name': 'Random Forest Classifier'}
    model = RandomForestClassifier()
    trained_model, accuracy = train_model(data, labels, model)
    print(f"Random Forest Accuracy: {accuracy * 100:.2f}%")
    save_model(trained_model, model_path, model_dict)


def logistic_regression_model(data, labels, model_path):
    """Train and save a Logistic Regression model."""
    model_dict = {'model_name': 'Logistic Regression'}
    model = LogisticRegression(max_iter=1000)
    trained_model, accuracy = train_model(data, labels, model)
    print(f"Logistic Regression Accuracy: {accuracy * 100:.2f}%")
    save_model(trained_model, model_path, model_dict)


def svm_model(data, labels, model_path):
    """Train and save a Support Vector Machine model."""
    model_dict = {'model_name': 'Support Vector Machine'}
    model = SVC()
    trained_model, accuracy = train_model(data, labels, model)
    print(f"SVM Accuracy: {accuracy * 100:.2f}%")
    save_model(trained_model, model_path, model_dict)


def xgboost_model(data, labels, model_path):
    """Train and save an XGBoost model."""
    model_dict = {'model_name': 'XGBoost'}
    model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
    trained_model, accuracy = train_model(data, labels, model)
    print(f"XGBoost Accuracy: {accuracy * 100:.2f}%")
    save_model(trained_model, model_path, model_dict)


def lightgbm_model(data, labels, model_path):
    """Train and save a LightGBM model."""
    model_dict = {'model_name': 'LightGBM'}
    model = lgb.LGBMClassifier()
    trained_model, accuracy = train_model(data, labels, model)
    print(f"LightGBM Accuracy: {accuracy * 100:.2f}%")
    save_model(trained_model, model_path, model_dict)


def catboost_model(data, labels, model_path):
    """Train and save a CatBoost model."""
    model_dict = {'model_name': 'CatBoost'}
    model = CatBoostClassifier(verbose=0)
    trained_model, accuracy = train_model(data, labels, model)
    print(f"CatBoost Accuracy: {accuracy * 100:.2f}%")
    save_model(trained_model, model_path, model_dict)


def naive_bayes_model(data, labels, model_path):
    """Train and save a Naive Bayes model."""
    model_dict = {'model_name': 'Naive Bayes'}
    model = GaussianNB()
    trained_model, accuracy = train_model(data, labels, model)
    print(f"Naive Bayes Accuracy: {accuracy * 100:.2f}%")
    save_model(trained_model, model_path, model_dict)


def knn_model(data, labels, model_path):
    """Train and save a k-Nearest Neighbors model."""
    model_dict = {'model_name': 'k-Nearest Neighbors'}
    model = KNeighborsClassifier()
    trained_model, accuracy = train_model(data, labels, model)
    print(f"k-NN Accuracy: {accuracy * 100:.2f}%")
    save_model(trained_model, model_path, model_dict)


def decision_tree_model(data, labels, model_path):
    """Train and save a Decision Tree model."""
    model_dict = {'model_name': 'Decision Tree'}
    model = DecisionTreeClassifier()
    trained_model, accuracy = train_model(data, labels, model)
    print(f"Decision Tree Accuracy: {accuracy * 100:.2f}%")
    save_model(trained_model, model_path, model_dict)


def lda_model(data, labels, model_path):
    """Train and save a Linear Discriminant Analysis model."""
    model_dict = {'model_name': 'Linear Discriminant Analysis'}
    model = LinearDiscriminantAnalysis()
    trained_model, accuracy = train_model(data, labels, model)
    print(f"LDA Accuracy: {accuracy * 100:.2f}%")
    save_model(trained_model, model_path, model_dict)


def main():
    dataset_path = r'static\files\datasets\dataset.pkl'

    # Load data
    data, labels = load_data(dataset_path)
    # Define models and their corresponding file paths
    models = [
        (lda_model, 'static/files/models/lda_model(balanced).pkl'),
        (logistic_regression_model, 'static/files/models/logistic_regression_model(balanced).pkl'),
        (svm_model, 'static/files/models/svm_model(balanced).pkl'),
        (naive_bayes_model, 'static/files/models/naive_bayes_model(balanced).pkl'),
        (decision_tree_model, 'static/files/models/decision_tree_model(balanced).pkl'),
        (random_forest_model, 'static/files/models/random_forest_model(balanced).pkl'),
    ]

    import time
    start_time = time.time()

    # Train and save each model
    for model_func, model_path in models:
        print(f"Training {model_func.__name__}...")

        print("Model Path:", model_path)
        model_func(data, labels, model_path)

    print("Total time taken:", time.time() - start_time)

if __name__ == "__main__":
    print("Starting model training...")
    main()
    print("Model training completed.")
    
    
# Training lda_model...
# Model Path: static/files/models/lda_model(unbalanced).pkl
# LDA Accuracy: 88.81%
# Training logistic_regression_model...
# Model Path: static/files/models/logistic_regression_model(unbalanced).pkl
# Logistic Regression Accuracy: 93.70%
# Training svm_model...
# Model Path: static/files/models/svm_model(unbalanced).pkl
# SVM Accuracy: 98.72%
# Training naive_bayes_model...
# Model Path: static/files/models/naive_bayes_model(unbalanced).pkl
# Naive Bayes Accuracy: 54.35%
# Training decision_tree_model...
# Model Path: static/files/models/decision_tree_model(unbalanced).pkl
# Decision Tree Accuracy: 96.29%
# Training random_forest_model...
# Model Path: static/files/models/random_forest_model(unbalanced).pkl
# Random Forest Accuracy: 99.16%
# Total time taken: 818.8792707920074
# Model training completed.



# : static/files/models/lda_model(balanced).pkl
# LDA Accuracy: 92.33%
# Training logistic_regression_model...
# Model Path: static/files/models/logistic_regression_model(balanced).pkl
# Logistic Regression Accuracy: 95.80%
# Training svm_model...
# Model Path: static/files/models/svm_model(balanced).pkl
# SVM Accuracy: 98.78%
# Training naive_bayes_model...
# Model Path: static/files/models/naive_bayes_model(balanced).pkl
# Naive Bayes Accuracy: 56.61%
# Training decision_tree_model...
# Model Path: static/files/models/decision_tree_model(balanced).pkl
# Decision Tree Accuracy: 96.92%
# Training random_forest_model...
# Model Path: static/files/models/random_forest_model(balanced).pkl
# Random Forest Accuracy: 99.33%
# Total time taken: 473.4092478752136
# Model training completed.