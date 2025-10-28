from flask import Flask, render_template, request, jsonify, send_from_directory
from datetime import datetime
from sqlalchemy import create_engine
import os
import json
import subprocess
import threading
from flask_talisman import Talisman

app = Flask(__name__)

if os.getenv('FLASK_ENV') == 'production':
    Talisman(app)

# Import functions and database engines from both data retrieval files
from data_retrieval import (
    get_zentracloud_data_from_db,
    get_thingspeak_data_from_db,
    engine
)

from data_retrieval_field import (
    get_zentracloud_data_from_db_field,
    get_thingspeak_data_from_db_field,
    engine as field_engine
)

# --- Global status file paths ---
ML_STATUS_FILE = os.path.join(os.getcwd(), 'JSON', 'ml_status.json')
DATASET_PATH = os.path.join(os.path.dirname(__file__), 'ML', 'dataset.xlsx')

def get_ml_status_info():
    """Reads the current status from the status file."""
    try:
        if os.path.exists(ML_STATUS_FILE):
            with open(ML_STATUS_FILE, 'r') as f:
                return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        pass
    return {'status': 'idle', 'message': 'ML process is not running.', 'progress': 0}

def check_ml_button_status():
    """Logic to decide if the 'Run ML Models' button should be enabled."""
    status_info = get_ml_status_info()
    if status_info['status'] == 'running':
        return False, "ML models are currently running."

    enable_button = True
    status_message = ""

    # Check for the existence of the dataset and at least one results file
    dataset_exists = os.path.exists(DATASET_PATH)
    results_rf_exists = os.path.exists(os.path.join(os.getcwd(), 'JSON', 'ml_results_RF.json'))
    
    if not dataset_exists:
        status_message = "Warning: dataset.xlsx not found. Button enabled to attempt run."
        enable_button = True
    elif not results_rf_exists:
        status_message = "No ML results found. Button enabled to generate results."
        enable_button = True
    else:
        dataset_mod_time = os.path.getmtime(DATASET_PATH)
        results_rf_mod_time = os.path.getmtime(os.path.join(os.getcwd(), 'JSON', 'ml_results_RF.json'))
        
        if results_rf_mod_time >= dataset_mod_time:
            enable_button = False
            status_message = "The current ML results are up-to-date with the dataset."
        else:
            enable_button = True
            status_message = "The dataset has been updated. New ML model run is recommended."
            
    return enable_button, status_message

def run_ml_script_in_background():
    """
    Function to be run in a separate thread.
    Executes the ML script and updates the status file.
    """
    try:
        # Initial status update
        with open(ML_STATUS_FILE, 'w') as f:
            json.dump({'status': 'running', 'message': 'Starting ML process...', 'progress': 0}, f)

        ml_script_path = os.path.join(os.path.dirname(__file__), 'ML', 'ml_antora.py')

        result = subprocess.run(['python', ml_script_path], capture_output=True, text=True, check=True)
        
        # Final status update on success
        with open(ML_STATUS_FILE, 'w') as f:
            json.dump({'status': 'completed', 'message': 'ML model executed successfully.', 'progress': 100, 'timestamp': datetime.now().isoformat()}, f)

        app.logger.info(f"ML script stdout: {result.stdout}")
        if result.stderr:
            app.logger.warning(f"ML script stderr: {result.stderr}")

    except subprocess.CalledProcessError as e:
        app.logger.error(f"Error running ML model script: {e.stderr}")
        with open(ML_STATUS_FILE, 'w') as f:
            json.dump({'status': 'error', 'message': f'Error running ML model: {e.stderr}', 'progress': 100}, f)
    except Exception as e:
        app.logger.error(f"Unexpected error in background ML process: {str(e)}")
        with open(ML_STATUS_FILE, 'w') as f:
            json.dump({'status': 'error', 'message': f'Unexpected error: {str(e)}', 'progress': 100}, f)


@app.route('/')
def index():
    return render_template('UI.html')

@app.route('/UI_Field.html')
def ui_field():
    return render_template('UI_Field.html')

@app.route('/ml_dashboard')
def ml_dashboard():
    enable_button, status_message = check_ml_button_status()
    return render_template('ML.html', enable_ml_button=enable_button, ml_status_message=status_message)

@app.route('/run_ml_model_async', methods=['POST'])
def run_ml_model_async():
    """
    Starts the ML model training in a non-blocking background thread.
    Returns immediately with a status message.
    """
    status_info = get_ml_status_info()
    if status_info['status'] == 'running':
        return jsonify({'status': 'error', 'message': 'ML process is already running.'}), 409

    # Start the background task in a new thread
    thread = threading.Thread(target=run_ml_script_in_background)
    thread.daemon = True # Allows the thread to exit with the main program
    thread.start()

    return jsonify({'status': 'success', 'message': 'ML model started in the background.'})

@app.route('/get_ml_status')
def get_ml_status():
    """Endpoint for the client to poll for ML job status."""
    return jsonify(get_ml_status_info())


@app.route('/get_ml_results')
def get_ml_results():
    try:
        model_name = request.args.get('model', 'RF') # Default to RF
        file_name = f'ml_results_{model_name.upper()}.json'
        results_file_path = os.path.join(os.getcwd(), 'JSON', file_name)

        if os.path.exists(results_file_path):
            with open(results_file_path, 'r') as f:
                data = json.load(f)
            return jsonify(data)
        else:
            app.logger.warning(f"{results_file_path} not found.")
            return jsonify({'error': 'ML results file not found'}), 404
    except json.JSONDecodeError:
        app.logger.error(f"{results_file_path} is not a valid JSON file.")
        return jsonify({'error': 'Invalid JSON file'}), 500
    except Exception as e:
        app.logger.error(f"Error serving ML results: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/json/plots/<filename>')
def serve_plot_image(filename):
    """Serve the ROC plot images from the JSON/plots directory."""
    return send_from_directory(os.path.join(os.getcwd(), 'JSON', 'plots'), filename)


@app.route('/get_zentracloud_data')
def get_zentracloud_data():
    try:
        start = request.args.get('start', '')
        end = request.args.get('end', '')

        if not start or not end:
            app.logger.warning("Missing or empty start_date and/or end_date in request")
            return jsonify({'error': 'Missing start_date or end_date'}), 400

        app.logger.info(f"Fetching ZentraCloud data from {start} to {end}")
        df = get_zentracloud_data_from_db(start, end, engine)

        if df.empty:
            app.logger.warning(f"No data found for ZentraCloud between {start} and {end}")
            return jsonify({'error': 'No data found for the specified range'}), 404

        data = df.to_dict(orient='list')
        app.logger.info(f"Returning ZentraCloud data with {len(df)} records")
        return jsonify(data)
    except Exception as e:
        app.logger.error(f"Error in /get_zentracloud_data: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/get_thingspeak_data')
def get_thingspeak_data():
    try:
        start = request.args.get('start', '')
        end = request.args.get('end', '')
        app.logger.info(f"Received request to fetch ThingSpeak data from {start} to {end}")

        df = get_thingspeak_data_from_db(start, end, engine)
        if df.empty:
            app.logger.warning(f"No data found for ThingSpeak between {start} and {end}")
            return jsonify({'error': 'No data found for the specified range'}), 404

        if 'id' in df.columns:
            df = df.drop(['id'], axis=1)

        data = df.to_dict(orient='list')
        app.logger.info(f"Returning ThingSpeak data with {len(df)} records")
        return jsonify(data)
    except Exception as e:
        app.logger.error(f"Error in /get_thingspeak_data: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/get_thingspeak_data_field')
def get_thingspeak_data_field():
    try:
        start = request.args.get('start', '')
        end = request.args.get('end', '')
        df = get_thingspeak_data_from_db_field(start, end, field_engine)
        if df.empty:
            return jsonify({'error': 'No data found for the specified range'}), 404
        data = df.to_dict(orient='list')
        return jsonify(data)
    except Exception as e:
        app.logger.error(f"Error in /get_thingspeak_data_field: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/get_zentracloud_data_1')
def get_zentracloud_data_1():
    try:
        start = request.args.get('start', '')
        end = request.args.get('end', '')
        df = get_zentracloud_data_from_db_field(start, end, field_engine, table_name='z6-15099_w-t&c-b-2_readings')
        if df.empty:
            return jsonify({'error': 'No data found for the specified range'}), 404
        data = df.to_dict(orient='list')
        return jsonify(data)
    except Exception as e:
        app.logger.error(f"Error in /get_zentracloud_data_1: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/get_zentracloud_data_2')
def get_zentracloud_data_2():
    try:
        start = request.args.get('start', '')
        end = request.args.get('end', '')
        df = get_zentracloud_data_from_db_field(start, end, field_engine, table_name='z6-29158_c-t-2_env_readings')
        if df.empty:
            return jsonify({'error': 'No data found for the specified range'}), 404
        data = df.to_dict(orient='list')
        return jsonify(data)
    except Exception as e:
        app.logger.error(f"Error in /get_zentracloud_data_2: {str(e)}")
        return jsonify({'error': str(e)}), 500