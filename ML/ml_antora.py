# -*- coding: utf-8 -*-
"""ML_Antora

This script is intended for local execution.
"""

import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.metrics import (
    accuracy_score, precision_score, f1_score, confusion_matrix,
    classification_report, roc_auc_score, roc_curve, auc
)
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical
import tensorflow as tf
from pathlib import Path
import joblib
import os

# === FILE PATHS FOR SAVING MODELS AND SCALERS ===
RF_MODEL_PATH = Path('ML/saved_models/random_forest_model.joblib')
SVM_MODEL_PATH = Path('ML/saved_models/svm_model.joblib')
LSTM_MODEL_PATH = Path('ML/saved_models/lstm_model.keras')
SCALER_LSTM_PATH = Path('ML/saved_models/scaler_lstm.joblib')
SCALER_SVM_PATH = Path('ML/saved_models/scaler_svm.joblib')
DATASET_PATH = Path('ML/dataset.xlsx')

# === FILE PATHS FOR SAVING RESULTS AND PLOTS ===
RF_RESULTS_PATH = Path('JSON/ml_results_RF.json')
LSTM_RESULTS_PATH = Path('JSON/ml_results_LSTM.json')
SVM_RESULTS_PATH = Path('JSON/ml_results_SVM.json')
STATUS_PATH = Path('JSON/ml_status.json')
PLOTS_DIR = Path('JSON/plots')

# === ENSURE DIRECTORIES EXIST ===
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
Path('ML/saved_models').mkdir(parents=True, exist_ok=True)
Path('JSON').mkdir(parents=True, exist_ok=True)


# === ENSURE REPRODUCIBILITY ===
def set_seeds(seed=42):
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

# === CHECK FOR GPU ===
def check_gpu():
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"GPUs available: {gpus}")
            return True
        except RuntimeError as e:
            print(e)
            return False
    print("No GPU found. Using CPU.")
    return False

# === DATA LOADING & PREPROCESSING (Load Once) ===
def load_and_preprocess_data(file_path):
    try:
        df = pd.read_excel(file_path)
        df['Timestamps'] = pd.to_datetime(df['Timestamps'])
        df['LANDSLIDE WARNING'] = df['LANDSLIDE WARNING'].astype('category')
        df['warning_code'] = df['LANDSLIDE WARNING'].cat.codes
        df = df.fillna(df.median(numeric_only=True))
        feature_cols = [col for col in df.columns if 'Port' in col]
        return df, feature_cols
    except FileNotFoundError:
        print(f"Error: The file {file_path} was not found.")
        return None, None

# === HELPER FUNCTIONS ===
def make_forecast_data(df, feature_cols, N):
    df_sorted = df.sort_values('Timestamps').reset_index(drop=True)
    X = df_sorted[feature_cols]
    y = df_sorted['warning_code'].shift(-N)
    valid_idx = y.dropna().index
    return X.loc[valid_idx], y.loc[valid_idx].astype(int)

def make_forecast_data_lstm(df, feature_cols, N, scaler, num_classes):
    df_sorted = df.sort_values('Timestamps').reset_index(drop=True)
    X = scaler.transform(df_sorted[feature_cols].values)
    y = df_sorted['warning_code'].shift(-N)
    valid_idx = y.dropna().index
    X = X[valid_idx]
    y = y.loc[valid_idx].astype(int).values
    y_cat = to_categorical(y, num_classes=num_classes)
    X = X.reshape((X.shape[0], 1, X.shape[1]))
    return X, y_cat, y

def make_forecast_data_svm(df, feature_cols, N, scaler):
    df_sorted = df.sort_values('Timestamps').reset_index(drop=True)
    X = scaler.transform(df_sorted[feature_cols])
    y = df_sorted['warning_code'].shift(-N)
    valid_idx = y.dropna().index
    return X[valid_idx], y.loc[valid_idx].astype(int)

def save_status(status, message, progress):
    status_data = {"status": status, "message": message, "progress": progress}
    with open(STATUS_PATH, 'w') as f:
        json.dump(status_data, f)

def save_results(results, file_path):
    with open(file_path, 'w') as f:
        json.dump(results, f, indent=4)

def plot_multiclass_roc(y_true_int, proba, class_names, title, filename):
    n_classes = len(class_names)
    y_bin = label_binarize(y_true_int, classes=np.arange(n_classes))

    fpr, tpr, roc_auc = {}, {}, {}
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_bin[:, i], proba[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    fpr["micro"], tpr["micro"], _ = roc_curve(y_bin.ravel(), proba.ravel())
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(n_classes):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= n_classes
    fpr["macro"], tpr["macro"] = all_fpr, mean_tpr
    roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])

    plt.figure()
    plt.plot(fpr["micro"], tpr["micro"], linestyle=':', label=f'micro-avg AUC={roc_auc["micro"]:.3f}')
    plt.plot(fpr["macro"], tpr["macro"], linestyle=':', label=f'macro-avg AUC={roc_auc["macro"]:.3f}')
    for i, name in enumerate(class_names):
        plt.plot(fpr[i], tpr[i], label=f'{name} (AUC={roc_auc[i]:.3f})')
    plt.plot([0, 1], [0, 1], linestyle='--')
    plt.xlim([0.0, 1.0]); plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend(loc='lower right')
    plt.savefig(PLOTS_DIR / filename)
    plt.close()

# === MAIN EXECUTION FUNCTIONS ===
def run_random_forest(df, feature_cols, label_map, num_classes):
    save_status("running", "Starting Random Forest model...", 20)
    
    if RF_MODEL_PATH.exists():
        clf_rf = joblib.load(RF_MODEL_PATH)
        print("Loaded existing Random Forest model.")
    else:
        save_status("running", "Training Random Forest model...", 25)
        X_rf = df[feature_cols]
        y_rf = df['warning_code']
        X_train_rf, X_temp_rf, y_train_rf, y_temp_rf = train_test_split(
            X_rf, y_rf, test_size=0.30, random_state=42, stratify=y_rf)
        clf_rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
        clf_rf.fit(X_train_rf, y_train_rf)
        RF_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(clf_rf, RF_MODEL_PATH)
        print("Trained and saved Random Forest model.")
    
    results_rf = {"roc_curves": {}}
    X_rf = df[feature_cols]
    y_rf = df['warning_code']
    X_train_rf, X_temp_rf, y_train_rf, y_temp_rf = train_test_split(
        X_rf, y_rf, test_size=0.30, random_state=42, stratify=y_rf)
    X_val_rf, X_test_rf, y_val_rf, y_test_rf = train_test_split(
        X_temp_rf, y_temp_rf, test_size=0.50, random_state=42, stratify=y_temp_rf)
    y_pred_rf = clf_rf.predict(X_test_rf)
    y_proba_rf = clf_rf.predict_proba(X_test_rf)
    
    roc_filename = "rf_current_roc.png"
    plot_multiclass_roc(y_test_rf, y_proba_rf, list(df['LANDSLIDE WARNING'].cat.categories),
                        'Random Forest ROC (Current)', roc_filename)
    results_rf["roc_curves"]["Current"] = str(PLOTS_DIR / roc_filename).replace("\\", "/")
    auc_macro_rf = roc_auc_score(y_test_rf, y_proba_rf, multi_class='ovr', average='macro')

    results_rf["Current"] = {
        "accuracy": accuracy_score(y_test_rf, y_pred_rf),
        "precision_macro": precision_score(y_test_rf, y_pred_rf, average='macro'),
        "f1_macro": f1_score(y_test_rf, y_pred_rf, average='macro'),
        "auc_macro": auc_macro_rf,  # Added this line
        "confusion_matrix": confusion_matrix(y_test_rf, y_pred_rf).tolist(),
        "classification_report": classification_report(
            y_test_rf, y_pred_rf, target_names=df['LANDSLIDE WARNING'].cat.categories, output_dict=True
        )
    }

    for N in [24, 48, 96]:
        X_N, y_N = make_forecast_data(df, feature_cols, N)
        X_train_N, X_test_N, y_train_N, y_test_N = train_test_split(
            X_N, y_N, test_size=0.2, random_state=42, stratify=y_N)
        clf_N = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
        clf_N.fit(X_train_N, y_train_N)
        y_pred_N = clf_N.predict(X_test_N)
        y_proba_N = clf_N.predict_proba(X_test_N)

        roc_filename = f"rf_{N}h_roc.png"
        plot_multiclass_roc(y_test_N, y_proba_N, list(df['LANDSLIDE WARNING'].cat.categories),
                            f'Random Forest ROC ({N}h Ahead)', roc_filename)
        results_rf["roc_curves"][f"{N // 24} Day{'s' if N > 24 else ''} Ahead"] = str(PLOTS_DIR / roc_filename).replace("\\", "/")
        auc_macro_N = roc_auc_score(y_test_N, y_proba_N, multi_class='ovr', average='macro')

        y_pred_full = clf_N.predict(X_N)
        first_10_predictions = [
            {"hour": i + 1, "predicted_warning": label_map[y_pred_full[i]]}
            for i in range(10)
        ]

        results_rf[f"{N // 24} Day{'s' if N > 24 else ''} Ahead"] = {
            "accuracy": accuracy_score(y_test_N, y_pred_N),
            "precision_macro": precision_score(y_test_N, y_pred_N, average='macro'),
            "f1_macro": f1_score(y_test_N, y_pred_N, average='macro'),
            "auc_macro": auc_macro_N,  # Added this line
            "confusion_matrix": confusion_matrix(y_test_N, y_pred_N).tolist(),
            "classification_report": classification_report(y_test_N, y_pred_N,
                target_names=df['LANDSLIDE WARNING'].cat.categories, output_dict=True
            ),
            "first_10_hour_predictions": first_10_predictions
        }
    
    save_results({"Random Forest": results_rf}, RF_RESULTS_PATH)
    save_status("running", "Random Forest complete.", 33)
    return True

def run_lstm(df, feature_cols, label_map, num_classes):
    save_status("running", "Starting LSTM model...", 33)
    
    if LSTM_MODEL_PATH.exists() and SCALER_LSTM_PATH.exists():
        model_lstm = load_model(LSTM_MODEL_PATH)
        scaler_lstm = joblib.load(SCALER_LSTM_PATH)
        print("Loaded existing LSTM model and scaler.")
    else:
        save_status("running", "Training LSTM model...", 40)
        scaler_lstm = StandardScaler()
        X_lstm_raw = df[feature_cols].values
        X_lstm = scaler_lstm.fit_transform(X_lstm_raw)
        y_lstm = df['warning_code'].values
        y_cat_lstm = to_categorical(y_lstm, num_classes=num_classes)
        X_lstm = X_lstm.reshape((X_lstm.shape[0], 1, X_lstm.shape[1]))
        
        X_train_lstm, X_temp_lstm, y_train_lstm, y_temp_lstm = train_test_split(
            X_lstm, y_cat_lstm, test_size=0.30, random_state=42, stratify=y_lstm)
        
        X_val_lstm, X_test_lstm, y_val_lstm, y_test_lstm = train_test_split(
            X_temp_lstm, y_temp_lstm, test_size=0.50, random_state=42, stratify=y_temp_lstm.argmax(axis=1)
        )
        
        model_lstm = Sequential([
            LSTM(32, input_shape=(1, X_lstm.shape[2]), return_sequences=False),
            Dropout(0.3),
            Dense(32, activation='relu'),
            Dense(num_classes, activation='softmax')
        ])
        model_lstm.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        model_lstm.fit(X_train_lstm, y_train_lstm, epochs=10, batch_size=32, validation_data=(X_val_lstm, y_val_lstm), verbose=0)
        
        LSTM_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        model_lstm.save(LSTM_MODEL_PATH)
        joblib.dump(scaler_lstm, SCALER_LSTM_PATH)
        print("Trained and saved LSTM model and scaler.")

    results_lstm = {"roc_curves": {}}
    X_lstm = scaler_lstm.transform(df[feature_cols].values).reshape((df.shape[0], 1, len(feature_cols)))
    y_lstm = df['warning_code'].values
    y_cat_lstm = to_categorical(y_lstm, num_classes=num_classes)

    X_train_lstm, X_temp_lstm, y_train_lstm, y_temp_lstm = train_test_split(X_lstm, y_cat_lstm, test_size=0.30, random_state=42, stratify=y_lstm)
    X_val_lstm, X_test_lstm, y_val_lstm, y_test_lstm = train_test_split(
        X_temp_lstm, y_temp_lstm, test_size=0.50, random_state=42, stratify=np.argmax(y_temp_lstm, axis=1))

    y_pred_lstm = model_lstm.predict(X_test_lstm)
    y_pred_label_lstm = np.argmax(y_pred_lstm, axis=1)
    y_test_label_lstm = np.argmax(y_test_lstm, axis=1)
    
    roc_filename = "lstm_current_roc.png"
    plot_multiclass_roc(y_test_label_lstm, y_pred_lstm, list(df['LANDSLIDE WARNING'].cat.categories),
                        'LSTM ROC (Current)', roc_filename)
    results_lstm["roc_curves"]["Current"] = str(PLOTS_DIR / roc_filename).replace("\\", "/")
    auc_macro_lstm = roc_auc_score(y_test_label_lstm, y_pred_lstm, multi_class='ovr', average='macro')

    results_lstm["Current"] = {
        "accuracy": accuracy_score(y_test_label_lstm, y_pred_label_lstm),
        "precision_macro": precision_score(y_test_label_lstm, y_pred_label_lstm, average='macro'),
        "f1_macro": f1_score(y_test_label_lstm, y_pred_label_lstm, average='macro'),
        "auc_macro": auc_macro_lstm, # Added this line
        "confusion_matrix": confusion_matrix(y_test_label_lstm, y_pred_label_lstm).tolist(),
        "classification_report": classification_report(
            y_test_label_lstm, y_pred_label_lstm, target_names=df['LANDSLIDE WARNING'].cat.categories, output_dict=True
        )
    }

    for N in [24, 48, 96]:
        X_N, y_N_cat, y_N = make_forecast_data_lstm(df, feature_cols, N, scaler_lstm, num_classes)
        X_train_N, X_test_N, y_train_N_cat, y_test_N_cat, y_train_N, y_test_N = train_test_split(
            X_N, y_N_cat, y_N, test_size=0.2, random_state=42, stratify=y_N)
        
        y_pred_N = model_lstm.predict(X_test_N)
        y_pred_N_label = np.argmax(y_pred_N, axis=1)

        roc_filename = f"lstm_{N}h_roc.png"
        plot_multiclass_roc(y_test_N, y_pred_N, list(df['LANDSLIDE WARNING'].cat.categories),
                            f'LSTM ROC ({N}h Ahead)', roc_filename)
        results_lstm["roc_curves"][f"{N // 24} Day{'s' if N > 24 else ''} Ahead"] = str(PLOTS_DIR / roc_filename).replace("\\", "/")
        auc_macro_N = roc_auc_score(y_test_N, y_pred_N, multi_class='ovr', average='macro')

        y_pred_full = model_lstm.predict(X_N)
        y_pred_full_label = np.argmax(y_pred_full, axis=1)
        first_10_predictions = [
            {"hour": i + 1, "predicted_warning": label_map[y_pred_full_label[i]]}
            for i in range(10)
        ]

        results_lstm[f"{N // 24} Day{'s' if N > 24 else ''} Ahead"] = {
            "accuracy": accuracy_score(y_test_N, y_pred_N_label),
            "precision_macro": precision_score(y_test_N, y_pred_N_label, average='macro'),
            "f1_macro": f1_score(y_test_N, y_pred_N_label, average='macro'),
            "auc_macro": auc_macro_N, # Added this line
            "confusion_matrix": confusion_matrix(y_test_N, y_pred_N_label).tolist(),
            "classification_report": classification_report(y_test_N, y_pred_N_label,
                target_names=df['LANDSLIDE WARNING'].cat.categories, output_dict=True
            ),
            "first_10_hour_predictions": first_10_predictions
        }
    
    save_results({"LSTM": results_lstm}, LSTM_RESULTS_PATH)
    save_status("running", "LSTM complete.", 66)
    return True

def run_svm(df, feature_cols, label_map, num_classes):
    save_status("running", "Starting SVM model...", 66)
    
    if SVM_MODEL_PATH.exists() and SCALER_SVM_PATH.exists():
        clf_svm = joblib.load(SVM_MODEL_PATH)
        scaler_svm = joblib.load(SCALER_SVM_PATH)
        print("Loaded existing SVM model and scaler.")
    else:
        save_status("running", "Training SVM model...", 75)
        scaler_svm = StandardScaler()
        X_svm = scaler_svm.fit_transform(df[feature_cols])
        y_svm = df['warning_code'].values
        X_train_svm, X_temp_svm, y_train_svm, y_temp_svm = train_test_split(X_svm, y_svm, test_size=0.30, random_state=42, stratify=y_svm)
        
        clf_svm = SVC(kernel='rbf', class_weight='balanced', probability=True, random_state=42)
        clf_svm.fit(X_train_svm, y_train_svm)

        SVM_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(clf_svm, SVM_MODEL_PATH)
        joblib.dump(scaler_svm, SCALER_SVM_PATH)
        print("Trained and saved SVM model and scaler.")
    
    results_svm = {"roc_curves": {}}
    X_svm = scaler_svm.transform(df[feature_cols])
    y_svm = df['warning_code'].values
    X_train_svm, X_temp_svm, y_train_svm, y_temp_svm = train_test_split(X_svm, y_svm, test_size=0.30, random_state=42, stratify=y_svm)
    X_val_svm, X_test_svm, y_val_svm, y_test_svm = train_test_split(X_temp_svm, y_temp_svm, test_size=0.50, random_state=42, stratify=y_temp_svm)

    y_pred_svm = clf_svm.predict(X_test_svm)
    y_proba_svm = clf_svm.predict_proba(X_test_svm)

    roc_filename = "svm_current_roc.png"
    plot_multiclass_roc(y_test_svm, y_proba_svm, list(df['LANDSLIDE WARNING'].cat.categories),
                        'SVM ROC (Current)', roc_filename)
    results_svm["roc_curves"]["Current"] = str(PLOTS_DIR / roc_filename).replace("\\", "/")
    auc_macro_svm = roc_auc_score(y_test_svm, y_proba_svm, multi_class='ovr', average='macro')

    results_svm["Current"] = {
        "accuracy": accuracy_score(y_test_svm, y_pred_svm),
        "precision_macro": precision_score(y_test_svm, y_pred_svm, average='macro'),
        "f1_macro": f1_score(y_test_svm, y_pred_svm, average='macro'),
        "auc_macro": auc_macro_svm, # Added this line
        "confusion_matrix": confusion_matrix(y_test_svm, y_pred_svm).tolist(),
        "classification_report": classification_report(
            y_test_svm, y_pred_svm, target_names=df['LANDSLIDE WARNING'].cat.categories, output_dict=True
        )
    }
    
    for N in [24, 48, 96]:
        X_N, y_N = make_forecast_data_svm(df, feature_cols, N, scaler_svm)
        X_train_N, X_test_N, y_train_N, y_test_N = train_test_split(
            X_N, y_N, test_size=0.2, random_state=42, stratify=y_N)
        
        clf_N = joblib.load(SVM_MODEL_PATH)
        y_pred_N = clf_N.predict(X_test_N)
        y_proba_N = clf_N.predict_proba(X_test_N)

        roc_filename = f"svm_{N}h_roc.png"
        plot_multiclass_roc(y_test_N, y_proba_N, list(df['LANDSLIDE WARNING'].cat.categories),
                            f'SVM ROC ({N}h Ahead)', roc_filename)
        results_svm["roc_curves"][f"{N // 24} Day{'s' if N > 24 else ''} Ahead"] = str(PLOTS_DIR / roc_filename).replace("\\", "/")
        auc_macro_N = roc_auc_score(y_test_N, y_proba_N, multi_class='ovr', average='macro')

        y_pred_full = clf_N.predict(X_N)
        first_10_predictions = [
            {"hour": i + 1, "predicted_warning": label_map[y_pred_full[i]]}
            for i in range(10)
        ]

        results_svm[f"{N // 24} Day{'s' if N > 24 else ''} Ahead"] = {
            "accuracy": accuracy_score(y_test_N, y_pred_N),
            "precision_macro": precision_score(y_test_N, y_pred_N, average='macro'),
            "f1_macro": f1_score(y_test_N, y_pred_N, average='macro'),
            "auc_macro": auc_macro_N, # Added this line
            "confusion_matrix": confusion_matrix(y_test_N, y_pred_N).tolist(),
            "classification_report": classification_report(y_test_N, y_pred_N,
                target_names=df['LANDSLIDE WARNING'].cat.categories, output_dict=True
            ),
            "first_10_hour_predictions": first_10_predictions
        }

    save_results({"SVM": results_svm}, SVM_RESULTS_PATH)
    save_status("running", "SVM complete.", 99)
    return True

def run_all_models_sequentially():
    set_seeds(42)
    save_status("running", "Starting ML models...", 0)
    
    df, feature_cols = load_and_preprocess_data(DATASET_PATH)
    if df is None:
        save_status("error", "Data file not found.", 100)
        return
        
    label_map = dict(enumerate(df['LANDSLIDE WARNING'].cat.categories))
    num_classes = len(np.unique(df['warning_code'].values))
    
    run_random_forest(df, feature_cols, label_map, num_classes)
    run_lstm(df, feature_cols, label_map, num_classes)
    run_svm(df, feature_cols, label_map, num_classes)

    save_status("completed", "All ML models executed successfully.", 100)

if __name__ == '__main__':
    check_gpu()
    run_all_models_sequentially()