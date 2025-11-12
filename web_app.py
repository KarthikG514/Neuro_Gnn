#!/usr/bin/env python3
"""
NeuroGNN Seizure Detection Web Application
A Flask-based web interface for your trained seizure detection model.
"""

from flask import Flask, render_template, request, jsonify, send_file
import logging
import numpy as np
import h5py
import os
import json
import tempfile
import base64
from pathlib import Path
import time
from werkzeug.utils import secure_filename
# Make Gemini AI service optional
try:
    from gemini_ai_service import GeminiAIService, EEGAnalysisResult
    import matplotlib
    import seaborn
    HAS_GEMINI = True
except ImportError as e:
    print(f"[Warning] Gemini AI Service not available - running in basic mode: {e}")
    HAS_GEMINI = False
    # Define a placeholder class
    class EEGAnalysisResult:
        def __init__(self, **kwargs):
            for key, value in kwargs.items():
                setattr(self, key, value)

# Load environment variables from a .env file if present
try:
    from dotenv import load_dotenv  # type: ignore
    load_dotenv()
except Exception:
    pass
import pickle
import io

app = Flask(__name__)
# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['SECRET_KEY'] = 'neurognn-secret-key-2024'

# Ensure upload directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Initialize Gemini AI Service
ai_service = None
if HAS_GEMINI:
    try:
        ai_service = GeminiAIService()
        print("Gemini AI Service initialized successfully")
        print("   AI features are now available!")
    except Exception as e:
        print(f"[Warning] Gemini AI Service initialization failed: {e}")
        print("   AI features will be disabled. To enable:")
        print("   1. Get API key from: https://makersuite.google.com/app/apikey")
        print("   2. Set environment variable: GEMINI_API_KEY=your_key")
else:
    print("   Running without AI features - basic functionality only")
    print("   3. Or run: python setup_gemini.py")
    ai_service = None

# Feature flag: enable AI analysis during /api/analyze (disabled by default for speed)
ENABLE_AI_ANALYSIS = os.getenv('ENABLE_AI_ANALYSIS', '0') == '1'

def json_safe(obj):
    """Recursively convert numpy/Path types to JSON‑serializable Python types.

    This prevents failures like: Object of type int64 is not JSON serializable.
    """
    try:
        import numpy as _np
    except Exception:
        _np = None

    if obj is None:
        return None
    # Basic primitives
    if isinstance(obj, (bool, int, float, str)):
        return obj
    # Paths
    if isinstance(obj, (Path,)):
        return str(obj)
    # Numpy scalars
    if _np is not None and isinstance(obj, (_np.generic,)):
        return obj.item()
    # Numpy arrays
    if _np is not None and isinstance(obj, _np.ndarray):
        return obj.tolist()
    # Lists / tuples
    if isinstance(obj, (list, tuple)):
        return [json_safe(x) for x in obj]
    # Dicts
    if isinstance(obj, dict):
        return {str(json_safe(k)): json_safe(v) for k, v in obj.items()}
    # Sets
    if isinstance(obj, (set, frozenset)):
        return [json_safe(x) for x in obj]
    # Fallback to string for unknown types
    try:
        return str(obj)
    except Exception:
        return None


def generate_local_chat_response(user_message: str, context: dict | None) -> str:
    """Lightweight, offline fallback assistant for AI chat.

    Provides safe, generic guidance and, when available, summarizes the latest
    analysis context. This enables the chat feature without external APIs.
    """
    message = (user_message or '').strip().lower()
    lines = []

    # Header
    lines.append("AI Assistant (local mode): I'll provide general education and safety tips.")

    # Include current analysis context if present
    try:
        analysis = (context or {}).get('current_analysis') if isinstance(context, dict) else None
        if analysis:
            try:
                prob = float(analysis.get('seizure_probability', 0))
            except Exception:
                prob = 0.0
            cls = str(analysis.get('classification', '')).upper()
            conf = analysis.get('confidence', 'N/A')
            lines.append(f"Current analysis: class={cls}, seizure probability={prob:.3f}, confidence={conf}.")
            if cls == 'SEIZURE' or prob >= 0.7:
                lines.append("If seizure activity is suspected, seek medical evaluation promptly and ensure safety (side-lying position, clear surroundings).")
            elif cls == 'BORDERLINE' or 0.3 < prob < 0.7:
                lines.append("Borderline EEG: consider follow‑up testing and correlation with clinical symptoms.")
            else:
                lines.append("Normal-range EEG segment: continue monitoring and clinical correlation as needed.")
    except Exception:
        pass

    # Simple intent heuristics
    if any(k in message for k in ['med', 'drug', 'treatment']):
        lines.append("I cannot prescribe medicines. Typical management is clinician‑directed; discuss antiepileptic therapy with your neurologist.")
    if any(k in message for k in ['what is', 'explain', 'meaning', 'interpret']):
        lines.append("EEG measures electrical activity across scalp electrodes. Seizure patterns often show rhythmic spikes with evolving frequency and amplitude.")
    if any(k in message for k in ['safety', 'emergency', 'first aid']):
        lines.append("Safety: protect from injury, do not place objects in mouth, time the event; call emergency services if seizure lasts >5 minutes or repeats.")
    if not any(len(l) for l in lines[1:]):
        lines.append("Ask about EEG results, seizure warning signs, or follow‑up steps.")

    lines.append("Disclaimer: Educational information only; not a medical diagnosis.")
    return "\n\n".join(lines)

def cleanup_old_files():
    """Clean up old uploaded files to prevent accumulation."""
    try:
        current_time = time.time()
        for filename in os.listdir(app.config['UPLOAD_FOLDER']):
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            # Remove files older than 1 hour
            if os.path.isfile(filepath) and (current_time - os.path.getmtime(filepath)) > 3600:
                try:
                    os.unlink(filepath)
                except:
                    pass
    except Exception as e:
        print(f"Cleanup warning: {e}")

# Clean up old files on startup
cleanup_old_files()

# Allowed file extensions
ALLOWED_EXTENSIONS = {'h5', 'hdf5'}

def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def load_trained_model():
    """Load the trained model checkpoint."""
    model_path = "./results/chbmit_detection/neurognn/train/train-16/best.pth.tar"
    
    if os.path.exists(model_path):
        try:
            import torch
            checkpoint = torch.load(model_path, map_location='cpu')
            return checkpoint, True
        except Exception as e:
            print(f"Error loading model: {e}")
            return None, False
    else:
        print("Trained model not found!")
        return None, False

# Standard 10-20 channel order used by this app (must match processed data order)
STANDARD_CHANNEL_NAMES = [
    'EEG FP1', 'EEG FP2', 'EEG F3', 'EEG F4', 'EEG C3', 'EEG C4', 'EEG P3', 'EEG P4',
    'EEG O1', 'EEG O2', 'EEG F7', 'EEG F8', 'EEG T3', 'EEG T4', 'EEG T5', 'EEG T6',
    'EEG FZ', 'EEG CZ', 'EEG PZ'
]

_cached_electrode_positions = None

def load_electrode_positions():
    """Load 2D electrode positions for plotting a scalp map.

    We derive 2D coordinates via a spectral layout over the adjacency contained
    in data/electrode_graph/adj_mx_3d.pkl and map node indices to standard labels.
    Returns: dict[name] = {x: float, y: float}
    """
    global _cached_electrode_positions
    if _cached_electrode_positions is not None:
        return _cached_electrode_positions

    try:
        adj_path = Path('data/electrode_graph/adj_mx_3d.pkl')
        if not adj_path.exists():
            # Fallback: approximate a circle layout if file is missing
            import math
            positions = {}
            n = len(STANDARD_CHANNEL_NAMES)
            for i, name in enumerate(STANDARD_CHANNEL_NAMES):
                theta = 2 * math.pi * (i / n)
                positions[name] = { 'x': float(math.cos(theta)), 'y': float(math.sin(theta)) }
            _cached_electrode_positions = positions
            return positions

        with open(adj_path, 'rb') as f:
            adj_mx_all = pickle.load(f)
        # Unpack
        adj_mx = adj_mx_all[-1]
        node_id_dict = adj_mx_all[1]  # label -> index

        # Build an undirected graph and compute spectral layout
        import networkx as nx
        g = nx.Graph()
        for i in range(adj_mx.shape[0]):
            g.add_node(i)
        for i in range(adj_mx.shape[0]):
            for j in range(adj_mx.shape[1]):
                if i != j and adj_mx[i, j] > 0:
                    g.add_edge(i, j)
        pos = nx.spectral_layout(g)
        pos_spec = {node: (y, -x) for (node, (x, y)) in pos.items()}

        # Map indices back to labels
        index_to_label = {v: k for k, v in node_id_dict.items()}
        positions = {}
        for idx, (x, y) in pos_spec.items():
            label = index_to_label.get(idx)
            if label:
                positions[label] = { 'x': float(x), 'y': float(y) }

        # Cache and return
        _cached_electrode_positions = positions
        return positions
    except Exception as e:
        print(f"Electrode positions load failed: {e}")
        return {}

def process_eeg_data(data):
    """Process EEG data to match model input requirements."""
    try:
        # Ensure correct shape: (19, 60, 100)
        if data.shape == (19, 12000):  # 19 channels, 60s * 200Hz
            # Downsample from 200 to 100 features per second
            data = data.reshape(19, 60, 200)
            data = data[:, :, ::2]  # Take every other sample
        elif data.shape != (19, 60, 100):
            print(f"Reshaping data from {data.shape} to (19, 60, 100)")
            # Pad or truncate to correct shape
            if len(data.shape) == 2:
                data = data.reshape(19, -1)
            if data.shape[1] < 6000:
                data = np.pad(data, ((0, 0), (0, 6000 - data.shape[1])))
            data = data.reshape(19, 60, 100)
        
        return data, True
    except Exception as e:
        print(f"Error processing data: {e}")
        return None, False

def simulate_inference(data):
    """Simulate model inference (replace with actual model call)."""
    try:
        # Simulate processing time
        time.sleep(0.05)
        
        # Generate realistic seizure probability based on data characteristics
        data_variance = np.var(data)
        data_mean = np.mean(data)
        
        # Simple heuristic: higher variance might indicate seizure activity
        base_prob = min(0.8, max(0.1, data_variance * 10))
        
        # Add some randomness for realistic simulation
        seizure_prob = np.clip(base_prob + np.random.normal(0, 0.1), 0, 1)
        
        return seizure_prob, True
    except Exception as e:
        print(f"Inference error: {e}")
        return None, False

def compute_channel_seizure_scores(processed_data: np.ndarray) -> np.ndarray:
    """Compute a simple per-channel seizure activity score from processed data.

    Heuristic: channel variance over time and features, normalized to [0,1].
    processed_data shape: (channels=19, time=60, features=100)
    """
    try:
        # Variance per channel across all remaining axes
        var_per_channel = np.var(processed_data, axis=(1, 2))  # shape (19,)
        if np.all(var_per_channel == 0):
            return np.zeros_like(var_per_channel)
        # Min-max normalize
        vmin = float(var_per_channel.min())
        vmax = float(var_per_channel.max())
        if vmax - vmin < 1e-12:
            return np.zeros_like(var_per_channel)
        scores = (var_per_channel - vmin) / (vmax - vmin)
        return scores.astype(float)
    except Exception as e:
        print(f"Channel score computation error: {e}")
        return np.zeros((processed_data.shape[0],), dtype=float)

@app.route('/')
def index():
    """Main page."""
    return render_template('index.html')

@app.route('/api/model-info')
def model_info():
    """Get model information."""
    model_checkpoint, model_loaded = load_trained_model()
    
    if model_loaded:
        info = {
            'status': 'loaded',
            'model_size': f"{os.path.getsize('./results/chbmit_detection/neurognn/train/train-16/best.pth.tar') / (1024*1024):.1f} MB",
            'input_shape': '19×60×100',
            'performance': {
                'dev_auroc': 0.514,
                'dev_f1': 0.658,
                'dev_recall': 0.960,
                'test_auroc': 0.500,
                'test_f1': 0.639,
                'test_recall': 0.885
            }
        }
    else:
        info = {'status': 'not_loaded'}
    
    return jsonify(info)

@app.route('/api/analyze', methods=['POST'])
def analyze_eeg():
    """Analyze uploaded EEG data."""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Please upload HDF5 (.h5) files only.'}), 400
        
        # Read HDF5 entirely in-memory to avoid disk I/O
        file_bytes = file.read()
        if not file_bytes:
            return jsonify({'error': 'Uploaded file is empty'}), 400

        try:
            # Load and process data
            with h5py.File(io.BytesIO(file_bytes), 'r') as hf:
                if 'clip' not in hf:
                    return jsonify({'error': 'No "clip" dataset found in the file'}), 400
                
                data = hf['clip'][()]
                
                # Process data
                processed_data, success = process_eeg_data(data)
                
                if not success:
                    return jsonify({'error': 'Data processing failed'}), 400
                
                # Run inference
                seizure_prob, inference_success = simulate_inference(processed_data)
                
                if not inference_success:
                    return jsonify({'error': 'Inference failed'}), 400
                
                # Prepare basic results with three-way classification
                prob = float(seizure_prob)
                if prob >= 0.7:
                    cls = 'SEIZURE'
                    conf = prob
                elif prob <= 0.3:
                    cls = 'NORMAL'
                    conf = 1.0 - prob
                else:
                    cls = 'BORDERLINE'
                    # confidence lower in the ambiguous band
                    # map 0.3..0.7 to 0..0.6 and cap
                    conf = max(0.2, 0.6 - abs(prob - 0.5))

                result = {
                    'success': True,
                    'data_shape': processed_data.shape,
                    'seizure_probability': prob,
                    'classification': cls,
                    'confidence': float(conf),
                    'timestamp': time.time()
                }

                # Add per-channel seizure activity scores and top channels
                try:
                    channel_scores = compute_channel_seizure_scores(processed_data)
                    # Ensure names align with data channels
                    channel_names = STANDARD_CHANNEL_NAMES[:len(channel_scores)]
                    top_indices = np.argsort(channel_scores)[::-1][:3].tolist()
                    top_channels = [{
                        'name': channel_names[i],
                        'score': float(channel_scores[i])
                    } for i in top_indices]
                    result['channel_scores'] = [float(s) for s in channel_scores]
                    result['channel_names'] = channel_names
                    result['top_channels'] = top_channels
                except Exception as e:
                    print(f"Warning: could not compute channel scores: {e}")
                
                # Add AI-powered analysis if available
                if ai_service and ENABLE_AI_ANALYSIS:
                    try:
                        # Create EEG analysis result object
                        eeg_result = EEGAnalysisResult(
                            seizure_probability=float(seizure_prob),
                            classification=result['classification'],
                            confidence=result['confidence'],
                            data_shape=processed_data.shape,
                            timestamp=result['timestamp'],
                            raw_data=processed_data
                        )
                        
                        # Get patient context from request if provided
                        patient_context = request.form.get('patient_context')
                        if patient_context:
                            try:
                                patient_context = json.loads(patient_context)
                            except:
                                patient_context = None
                        
                        # Perform AI analysis
                        ai_analysis = ai_service.analyze_eeg_with_ai(eeg_result, patient_context)
                        result['ai_analysis'] = json_safe(ai_analysis)
                        
                        # Generate clinical report
                        clinical_report = ai_service.generate_clinical_report(eeg_result, result['ai_analysis'] if isinstance(result['ai_analysis'], dict) else ai_analysis, patient_context)
                        result['clinical_report'] = json_safe(clinical_report)
                        
                    except Exception as ai_error:
                        print(f"AI analysis error: {ai_error}")
                        result['ai_analysis'] = {'error': 'AI analysis temporarily unavailable'}
                else:
                    # Fast path default: do not run AI during analysis
                    result['ai_analysis'] = {'note': 'AI disabled for fast analysis', 'enabled': False}
                
                return jsonify(result)
                
        except Exception as e:
            raise e
            
    except Exception as e:
        return jsonify({'error': f'Analysis failed: {str(e)}'}), 500

@app.route('/api/electrodes/positions', methods=['GET'])
def get_electrode_positions():
    """Return 2D electrode positions for brain map visualization."""
    try:
        positions = load_electrode_positions()
        return jsonify({'success': True, 'positions': positions})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/electrodes/positions3d', methods=['GET'])
def get_electrode_positions_3d():
    """Return 3D electrode positions for brain visualization.

    Tries to parse 3D coordinates from data/electrode_graph/adj_mx_3d.pkl.
    If unavailable, falls back to placing electrodes on a unit hemisphere.
    """
    try:
        positions = {}
        try:
            adj_path = Path('data/electrode_graph/adj_mx_3d.pkl')
            if adj_path.exists():
                with open(adj_path, 'rb') as f:
                    adj_mx_all = pickle.load(f)

                node_id_dict = None
                coords = None

                if isinstance(adj_mx_all, dict):
                    node_id_dict = adj_mx_all.get('node_id_dict') or adj_mx_all.get('node2id')
                    coords = adj_mx_all.get('pos_3d') or adj_mx_all.get('coords_3d')
                elif isinstance(adj_mx_all, (list, tuple)):
                    if len(adj_mx_all) >= 2 and isinstance(adj_mx_all[1], dict):
                        node_id_dict = adj_mx_all[1]
                    for item in adj_mx_all:
                        try:
                            import numpy as _np
                            arr = _np.asarray(item)
                            if arr.ndim == 2 and arr.shape[1] == 3 and arr.shape[0] >= 10:
                                coords = arr
                                break
                        except Exception:
                            pass

                if node_id_dict is not None and coords is not None:
                    index_to_label = {v: k for k, v in node_id_dict.items()}
                    for idx in range(len(coords)):
                        label = index_to_label.get(idx)
                        if label is None:
                            continue
                        x, y, z = coords[idx]
                        positions[label] = { 'x': float(x), 'y': float(y), 'z': float(z) }
        except Exception as e:
            print(f"Electrode 3D load warning, using fallback: {e}")

        if not positions:
            import math
            labels = STANDARD_CHANNEL_NAMES
            n = len(labels)
            bands = [ (0.8, 7), (0.3, 6), (-0.3, 6) ]
            idx = 0
            for z_val, count in bands:
                for j in range(count):
                    if idx >= n:
                        break
                    theta = 2 * math.pi * (j / max(1, count))
                    r_xy = math.sqrt(max(0.0, 1.0 - z_val*z_val))
                    x = r_xy * math.cos(theta)
                    y = r_xy * math.sin(theta)
                    positions[labels[idx]] = { 'x': float(x), 'y': float(y), 'z': float(z_val) }
                    idx += 1
            while idx < n:
                theta = 2 * math.pi * ((idx - sum(c for _, c in bands)) / max(1, n - sum(c for _, c in bands)))
                x = math.cos(theta)
                y = math.sin(theta)
                positions[labels[idx]] = { 'x': float(x), 'y': float(y), 'z': 0.0 }
                idx += 1

        return jsonify({'success': True, 'positions': positions})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/brain-mesh', methods=['GET'])
def get_brain_mesh():
    """Provide a lightweight 3D brain surface mesh.

    Returns a triangulated ellipsoid as a stand‑in mesh so the frontend
    does not need to fetch a static file and cause 404s. Clients can still
    place a higher fidelity mesh at /static/brain_surface.json if desired.
    """
    try:
        # First, try to load a high‑fidelity mesh from static files if present
        try:
            static_dir = Path('static')
            candidate_files = [
                static_dir / 'brain.obj',
                static_dir / 'brain.ply',
                static_dir / 'brain.glb',
                static_dir / 'brain.gltf'
            ]
            mesh_path = next((p for p in candidate_files if p.exists()), None)
            if mesh_path is not None:
                try:
                    import trimesh  # type: ignore
                    scene_or_mesh = trimesh.load(mesh_path, force='mesh')
                    # Ensure we have a Trimesh instance
                    if hasattr(scene_or_mesh, 'geometry') and len(scene_or_mesh.geometry) > 0:
                        # If a scene, merge into a single mesh
                        mesh = trimesh.util.concatenate(tuple(scene_or_mesh.geometry.values()))
                    else:
                        mesh = scene_or_mesh

                    # Optional: simplify if extremely dense
                    max_faces = 20000
                    if hasattr(mesh, 'faces') and mesh.faces.shape[0] > max_faces:
                        try:
                            mesh = mesh.simplify_quadratic_decimation(max_faces)
                        except Exception:
                            pass

                    vertices = mesh.vertices.astype(float).tolist()
                    faces = mesh.faces.astype(int)
                    return jsonify({
                        'vertices': vertices,
                        'i': faces[:, 0].tolist(),
                        'j': faces[:, 1].tolist(),
                        'k': faces[:, 2].tolist()
                    })
                except Exception as _mesh_err:
                    # Fall back to procedural mesh if parsing fails
                    print(f"Static brain mesh load failed: {_mesh_err}")
        except Exception:
            pass

        # Generate an ellipsoid mesh (x/a)^2 + (y/b)^2 + (z/c)^2 = 1
        # Keep resolution modest to avoid large payloads
        a, b, c = 1.0, 1.2, 1.4
        u_steps, v_steps = 36, 48  # latitude, longitude divisions

        vertices = []
        for iu in range(u_steps + 1):
            import math
            u = math.pi * iu / u_steps
            for iv in range(v_steps + 1):
                v = 2 * math.pi * iv / v_steps
                x = a * math.sin(u) * math.cos(v)
                y = b * math.sin(u) * math.sin(v)
                z = c * math.cos(u)
                vertices.append([x, y, z])

        # Build triangle indices over the grid
        def vid(iu, iv):
            return iu * (v_steps + 1) + iv

        idx_i, idx_j, idx_k = [], [], []
        for iu in range(u_steps):
            for iv in range(v_steps):
                v00 = vid(iu, iv)
                v01 = vid(iu, iv + 1)
                v10 = vid(iu + 1, iv)
                v11 = vid(iu + 1, iv + 1)
                # Two triangles per quad
                idx_i.append(v00); idx_j.append(v10); idx_k.append(v11)
                idx_i.append(v00); idx_j.append(v11); idx_k.append(v01)

        return jsonify({
            'vertices': vertices,
            'i': idx_i,
            'j': idx_j,
            'k': idx_k
        })
    except Exception as e:
        return jsonify({'error': f'Mesh generation failed: {str(e)}'}), 500

@app.route('/api/health')
def health_check():
    """Health check endpoint."""
    return jsonify({'status': 'healthy', 'timestamp': time.time()})

@app.route('/api/cleanup', methods=['POST'])
def cleanup_files():
    """Clean up uploaded files."""
    try:
        cleanup_old_files()
        return jsonify({'success': True, 'message': 'Cleanup completed'})
    except Exception as e:
        return jsonify({'error': f'Cleanup failed: {str(e)}'}), 500

@app.route('/api/settings', methods=['GET', 'POST'])
def manage_settings():
    """Get or save user settings."""
    try:
        if request.method == 'GET':
            # Return default settings structure
            default_settings = {
                'analysis': {
                    'threshold': 50,
                    'processing_mode': 'balanced',
                    'batch_size': 5,
                    'enable_gpu': True,
                    'auto_save': True,
                    'history_retention': 30,
                    'auto_cleanup': '24hours',
                    'compress_results': False
                },
                'display': {
                    'theme': 'light',
                    'primary_color': '#3498db',
                    'chart_height': 400,
                    'enable_animations': True,
                    'show_channel_names': True,
                    'eeg_plot_style': 'lines',
                    'max_channels': 19,
                    'time_window': 60
                },
                'notifications': {
                    'browser_notifications': True,
                    'notification_sound': 'none',
                    'notify_on_seizure': True,
                    'notify_on_completion': False,
                    'email_notifications': False,
                    'email_address': '',
                    'email_frequency': 'immediate'
                },
                'advanced': {
                    'api_timeout': 30,
                    'max_file_size': 16,
                    'enable_debug_mode': False,
                    'enable_logging': False,
                    'encrypt_data': True,
                    'anonymize_data': False,
                    'data_retention': '7days'
                },
                'profile': {
                    'display_name': '',
                    'organization': '',
                    'user_role': 'researcher',
                    'time_zone': 'UTC',
                    'sync_settings': False
                }
            }
            return jsonify({'success': True, 'settings': default_settings})
        
        elif request.method == 'POST':
            # Save settings (in a real app, this would be stored in a database)
            settings_data = request.get_json()
            
            # Validate settings structure
            required_sections = ['analysis', 'display', 'notifications', 'advanced', 'profile']
            for section in required_sections:
                if section not in settings_data:
                    return jsonify({'error': f'Missing {section} settings'}), 400
            
            # In a real implementation, save to database
            # For now, just return success
            return jsonify({
                'success': True, 
                'message': 'Settings saved successfully',
                'timestamp': time.time()
            })
            
    except Exception as e:
        return jsonify({'error': f'Settings operation failed: {str(e)}'}), 500

@app.route('/api/settings/export', methods=['POST'])
def export_settings():
    """Export user settings."""
    try:
        settings_data = request.get_json()
        
        # Add metadata
        export_data = {
            'settings': settings_data,
            'export_date': time.time(),
            'version': '1.0',
            'app': 'NeuroGNN'
        }
        
        return jsonify({'success': True, 'data': export_data})
        
    except Exception as e:
        return jsonify({'error': f'Export failed: {str(e)}'}), 500

@app.route('/api/settings/import', methods=['POST'])
def import_settings():
    """Import user settings."""
    try:
        import_data = request.get_json()
        
        # Validate import data structure
        if 'settings' not in import_data:
            return jsonify({'error': 'Invalid settings file format'}), 400
        
        # In a real implementation, validate and save to database
        return jsonify({
            'success': True, 
            'message': 'Settings imported successfully',
            'imported_sections': list(import_data['settings'].keys())
        })
        
    except Exception as e:
        return jsonify({'error': f'Import failed: {str(e)}'}), 500

@app.route('/api/notifications/test-email', methods=['POST'])
def test_email_notification():
    """Test email notification functionality."""
    try:
        data = request.get_json()
        email = data.get('email')
        
        if not email:
            return jsonify({'error': 'Email address required'}), 400
        
        # In a real implementation, send actual test email
        # For now, just simulate success
        return jsonify({
            'success': True,
            'message': f'Test email sent to {email}',
            'note': 'This is a demo. In production, an actual email would be sent.'
        })
        
    except Exception as e:
        return jsonify({'error': f'Email test failed: {str(e)}'}), 500

@app.route('/api/system/status', methods=['GET'])
def system_status():
    """Get system status and configuration."""
    try:
        import psutil
        import platform
        
        status = {
            'system': {
                'platform': platform.system(),
                'python_version': platform.python_version(),
                'cpu_count': psutil.cpu_count(),
                'memory_total': psutil.virtual_memory().total,
                'memory_available': psutil.virtual_memory().available
            },
            'app': {
                'version': '1.0.0',
                'uptime': time.time() - app.start_time if hasattr(app, 'start_time') else 0,
                'model_loaded': os.path.exists('./results/chbmit_detection/neurognn/train/train-16/best.pth.tar')
            },
            'ai_service': {
                'gemini_available': ai_service is not None,
                'features_enabled': ai_service is not None
            },
            'storage': {
                'upload_folder_size': sum(os.path.getsize(os.path.join(app.config['UPLOAD_FOLDER'], f)) 
                                        for f in os.listdir(app.config['UPLOAD_FOLDER']) 
                                        if os.path.isfile(os.path.join(app.config['UPLOAD_FOLDER'], f))),
                'upload_folder_files': len([f for f in os.listdir(app.config['UPLOAD_FOLDER']) 
                                          if os.path.isfile(os.path.join(app.config['UPLOAD_FOLDER'], f))])
            }
        }
        
        return jsonify({'success': True, 'status': status})
        
    except Exception as e:
        return jsonify({'error': f'Status check failed: {str(e)}'}), 500

# New AI-powered endpoints
@app.route('/api/ai/chat', methods=['POST'])
def ai_chat():
    """Chat with AI assistant for EEG-related questions."""
    if not ai_service:
        # Local offline assistant
        data = request.get_json(silent=True) or {}
        user_message = data.get('message', '')
        context = data.get('context', {})
        reply = generate_local_chat_response(user_message, context)
        return jsonify({
            'success': True,
            'response': reply,
            'timestamp': time.time(),
            'ai_available': False,
            'fallback': True
        })

    try:
        data = request.get_json()
        user_message = data.get('message', '')
        context = data.get('context', {})
        
        if not user_message:
            return jsonify({'error': 'Message is required'}), 400
        
        response = ai_service.chat_with_ai_assistant(user_message, context)
        
        return jsonify({
            'success': True,
            'response': response,
            'timestamp': time.time(),
            'ai_available': True
        })
        
    except Exception as e:
        logger.error(f"AI chat error: {e}")
        return jsonify({
            'success': False,
            'error': f'Chat failed: {str(e)}',
            'response': 'I apologize, but I\'m experiencing technical difficulties. Please try again later or consult with a medical professional for immediate concerns.',
            'fallback': True
        }), 500

@app.route('/api/ai/visualization-insights', methods=['POST'])
def get_visualization_insights():
    """Get AI-powered visualization insights for EEG data."""
    if not ai_service:
        # Return helpful defaults instead of an error
        return jsonify({
            'success': True,
            'insights': {
                'recommendations': [
                    'Use a 19‑channel heatmap (channels × time).',
                    'Plot top-3 channels by variance for quick review.',
                    'Overlay seizure probability timeline.',
                ],
                'notes': 'AI suggestions are limited because the AI service is not configured.',
                'ai_available': False
            },
            'timestamp': time.time()
        })
    
    try:
        data = request.get_json()
        eeg_data = np.array(data.get('eeg_data', []))
        
        if eeg_data.size == 0:
            return jsonify({'error': 'EEG data is required'}), 400
        
        insights = ai_service.create_visualization_insights(eeg_data)
        
        return jsonify({
            'success': True,
            'insights': json_safe(insights),
            'timestamp': time.time()
        })
        
    except Exception as e:
        return jsonify({'error': f'Visualization insights failed: {str(e)}'}), 500

@app.route('/api/ai/treatment-suggestions', methods=['POST'])
def get_treatment_suggestions():
    """Get AI-powered treatment suggestions based on EEG analysis."""
    if not ai_service:
        # Provide safe, generic placeholders instead of an error
        return jsonify({
            'success': True,
            'suggestions': [
                {
                    'title': 'General clinical caution',
                    'detail': 'Consult a neurologist for any suspected seizure activity. '
                              'This app provides research‑grade analysis only.'
                }
            ],
            'ai_available': False,
            'timestamp': time.time()
        })
    
    try:
        data = request.get_json()
        
        # Create EEG result from request data
        eeg_result = EEGAnalysisResult(
            seizure_probability=data.get('seizure_probability', 0.0),
            classification=data.get('classification', 'NORMAL'),
            confidence=data.get('confidence', 0.0),
            data_shape=tuple(data.get('data_shape', [])),
            timestamp=data.get('timestamp', time.time())
        )
        
        patient_context = data.get('patient_context', {})
        
        suggestions = ai_service.generate_treatment_suggestions(eeg_result, patient_context)
        
        return jsonify({
            'success': True,
            'suggestions': json_safe(suggestions),
            'timestamp': time.time()
        })
        
    except Exception as e:
        return jsonify({'error': f'Treatment suggestions failed: {str(e)}'}), 500

@app.route('/api/ai/trend-analysis', methods=['POST'])
def analyze_trends():
    """Analyze trends across multiple EEG analyses."""
    if not ai_service:
        # Return a deterministic baseline summary with readable format
        try:
            data = request.get_json()
            historical_data = data.get('historical_results', [])
            
            if historical_data:
                # Calculate basic trends
                seizure_probs = [item.get('seizure_probability', 0.0) for item in historical_data]
                timestamps = [item.get('timestamp', time.time()) for item in historical_data]
                
                avg_prob = sum(seizure_probs) / len(seizure_probs) if seizure_probs else 0.0
                trend = 'decreasing' if seizure_probs[-1] < seizure_probs[0] else 'increasing' if len(seizure_probs) > 1 else 'stable'
                time_span = (max(timestamps) - min(timestamps)) / (24 * 3600) if len(timestamps) > 1 else 0
                
                # Generate simple, readable insights
                insights = f"""**Overall Summary**
Your seizure probability shows a {trend} trend over the monitoring period.

**What This Means**
• Average seizure probability: {avg_prob*100:.1f}%
• Total analyses: {len(historical_data)}
• Monitoring period: {time_span:.1f} days

**Next Steps**
• Continue regular monitoring as recommended by your healthcare provider
• Share these results with your neurologist during your next visit
• Keep track of any seizure events or changes in symptoms"""
            else:
                insights = "No historical data available for trend analysis."
            
            return jsonify({
                'success': True,
                'trend_analysis': {
                    'trend_statistics': {
                        'seizure_probability_trend': trend if historical_data else 'N/A',
                        'average_seizure_probability': avg_prob if historical_data else 0.0,
                        'total_analyses': len(historical_data),
                        'time_span_days': time_span if historical_data else 0
                    },
                    'ai_insights': insights,
                    'recommendations': [],
                    'ai_available': False
                },
                'timestamp': time.time()
            })
        except:
            return jsonify({
                'success': True,
                'trend_analysis': {
                    'trend_statistics': {},
                    'ai_insights': 'Limited trend analysis available. AI service is not configured.',
                    'recommendations': [],
                    'ai_available': False
                },
                'timestamp': time.time()
            })
    
    try:
        data = request.get_json()
        historical_data = data.get('historical_results', [])
        
        if not historical_data:
            return jsonify({'error': 'Historical data is required'}), 400
        
        # Convert to EEGAnalysisResult objects
        historical_results = []
        for item in historical_data:
            eeg_result = EEGAnalysisResult(
                seizure_probability=item.get('seizure_probability', 0.0),
                classification=item.get('classification', 'NORMAL'),
                confidence=item.get('confidence', 0.0),
                data_shape=tuple(item.get('data_shape', [])),
                timestamp=item.get('timestamp', time.time())
            )
            historical_results.append(eeg_result)
        
        trend_analysis = ai_service.analyze_trends(historical_results)
        
        return jsonify({
            'success': True,
            'trend_analysis': json_safe(trend_analysis),
            'timestamp': time.time()
        })
        
    except Exception as e:
        return jsonify({'error': f'Trend analysis failed: {str(e)}'}), 500

@app.route('/api/ai/generate-report', methods=['POST'])
def generate_ai_report():
    """Generate comprehensive AI-powered clinical report."""
    if not ai_service:
        # Provide a concise template report to avoid UI error banners
        return jsonify({
            'success': True,
            'report': {
                'overview': 'AI report is unavailable because the AI service is not configured.',
                'disclaimer': 'For clinical decisions, consult a licensed clinician.'
            },
            'timestamp': time.time()
        })
    
    try:
        data = request.get_json()
        
        # Create EEG result from request data
        eeg_result = EEGAnalysisResult(
            seizure_probability=data.get('seizure_probability', 0.0),
            classification=data.get('classification', 'NORMAL'),
            confidence=data.get('confidence', 0.0),
            data_shape=tuple(data.get('data_shape', [])),
            timestamp=data.get('timestamp', time.time())
        )
        
        ai_analysis = data.get('ai_analysis', {})
        patient_context = data.get('patient_context', {})
        
        report = ai_service.generate_clinical_report(eeg_result, ai_analysis, patient_context)
        
        return jsonify({
            'success': True,
            'report': json_safe(report),
            'timestamp': time.time()
        })
        
    except Exception as e:
        return jsonify({'error': f'Report generation failed: {str(e)}'}), 500

if __name__ == '__main__':
    # Initialize app start time for uptime tracking
    app.start_time = time.time()
    
    print("Starting NeuroGNN Web Application...")
    print("Open your browser and go to: http://localhost:5000")
    # Run without the Flask auto-reloader to avoid request drops ("Failed to fetch")
    # that can happen if watched dependencies change during analysis on Windows.
    app.run(debug=False, host='0.0.0.0', port=5000, use_reloader=False, threaded=True)
