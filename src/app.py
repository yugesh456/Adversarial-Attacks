from flask import Flask, render_template, send_from_directory, jsonify
import os
import subprocess
import threading

app = Flask(__name__)

# Configuration
DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
SRC_DIR = os.path.dirname(__file__)

@app.route('/')
def index():
    # check available images
    images = {
        'clean': 'stop_sign.png',
        'basic_attack': 'attack_result.png',
        'yolo_attack': 'yolo_attack_result.png',
        'detection': 'detection_result.png'
    }
    
    # Check existence
    available = {}
    for key, filename in images.items():
        if os.path.exists(os.path.join(DATA_DIR, filename)):
            available[key] = filename
            
    return render_template('index.html', images=available)

@app.route('/data/<path:filename>')
def serve_image(filename):
    return send_from_directory(DATA_DIR, filename)

@app.route('/run/<task>')
def run_task(task):
    """
    Endpoints to trigger scripts.
    task: 'basic', 'yolo', 'defense'
    """
    script_map = {
        'basic': 'basic_attack_demo.py',
        'yolo': 'yolo_pgd_attack.py',
        'defense': 'defense_autoencoder.py'
    }
    
    if task not in script_map:
        return jsonify({'status': 'error', 'message': 'Invalid task'}), 400
        
    script_path = os.path.join(SRC_DIR, script_map[task])
    
    def run_script():
        # Set env var for OpenMP
        env = os.environ.copy()
        env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
        subprocess.run(["python", script_path], env=env, cwd=os.path.join(SRC_DIR, '..'))

    # Run in thread to not block server
    thread = threading.Thread(target=run_script)
    thread.start()
    
    return jsonify({'status': 'success', 'message': f'Started {task} task. Watch terminal for progress.'})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
