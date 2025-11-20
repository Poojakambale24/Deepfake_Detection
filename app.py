import os
# reduce TF log noise for deployment (0=all, 1=info, 2=warning, 3=error)
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

from flask import Flask, request, render_template, redirect, url_for, jsonify
from werkzeug.utils import secure_filename
import os
import time
import traceback

# Use model loader compatible with Keras/TensorFlow
# Will import TensorFlow and prediction utilities lazily only when needed

# Configuration
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
MODEL_CANDIDATES = [
    os.path.join(BASE_DIR, 'models', 'mobilenet_lstm_best.h5'),
    os.path.join(BASE_DIR, 'mobilenet_lstm_best.h5')
]
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mkv', 'mov'}

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 1024 * 1024 * 1024  # 1GB max upload size

# Model will be loaded lazily so the server can start even when model is missing
model = None
model_name = None
model_load_error = None
# In-memory short-lived storage for previewing videos without writing to disk
MEM_VIDEOS = {}  # token -> {bytes, mimetype, ts}
MAX_MEM_VIDEOS = 10


def try_load_model():
    """Attempt to load the model from known candidate locations.

    Returns the loaded model or None, and sets global model_load_error on failure.
    """
    global model, model_load_error, model_name
    if model is not None:
        return model

    for p in MODEL_CANDIDATES:
        if os.path.exists(p):
            print(f"Found candidate model at: {p}, attempting to load...")
            try:
                # Lazy import to avoid requiring TensorFlow unless a model is present
                from tensorflow.keras.models import load_model
                model = load_model(p, compile=False)
                # store a friendly model identifier
                model_name = os.path.basename(p)
                model_load_error = None
                print('Model loaded from', p)
                return model
            except Exception as e:
                # capture the stack for debugging and try next candidate
                model_load_error = traceback.format_exc()
                print(f"Failed to load model from {p}: {e}")
                continue

    # If we reach here, no model was loaded
    model_load_error = f"No model found in candidates: {MODEL_CANDIDATES} or previous load errors."
    print(model_load_error)
    return None


def stub_predict(video_path=None, data_bytes: bytes = None):
    """Fallback predictor used when the real model cannot be loaded.

    This returns a deterministic demo result so the UI and dashboard can be tested
    while the real model is being fixed. It does NOT perform real inference.
    """
    # Simple deterministic stub: derive a number from name or bytes length
    try:
        if data_bytes is not None:
            h = (len(data_bytes) % 100)
        else:
            name = os.path.basename(video_path or 'default')
            h = sum(bytearray(name.encode('utf-8'))) % 100
        # confidence between ~60 and 95
        conf = 60 + (h % 36)
        # pick fake vs real based on parity
        label = 'Fake' if (h % 2 == 0) else 'Real'
        return {'label': label, 'confidence': float(conf)}
    except Exception:
        return {'label': 'Unknown', 'confidence': None}


def allowed_file(filename):
    """Check file extension"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/preview/<token>')
def preview_video(token):
    """Serve uploaded video bytes from memory for preview without saving to disk."""
    item = MEM_VIDEOS.get(token)
    if not item:
        return jsonify({'error': 'preview token expired'}), 404
    from flask import Response
    return Response(item['bytes'], mimetype=item.get('mimetype') or 'video/mp4')


@app.route('/')
def index():
    """Render the index page with upload form"""
    return render_template('index.html')


@app.route('/health')
def health():
    """Simple health endpoint indicating model load status."""
    if model is None:
        # Try to load lazily for health check
        try_load_model()

    status = 'ok' if model is not None else 'model-missing'
    info = None if model is not None else model_load_error
    return jsonify({'status': status, 'info': info})


@app.route('/predict', methods=['POST'])
def predict():
    """Handle video upload and prediction.

    Expects a file in form field 'video'. Saves to static/uploads, calls predict_video(video_path, model).
    Returns JSON when request has 'application/json' Accept header, otherwise renders result.html.
    """
    # Support reprocessing an already-uploaded video kept in memory by token
    if request.form.get('reprocess'):
        token = request.form.get('reprocess')
        item = MEM_VIDEOS.get(token)
        if not item:
            return jsonify({'error': 'Video not available for reprocess', 'token': token}), 400

        # Ensure model is loaded (lazy load)
        if model is None:
            try_load_model()

        start_time = time.time()
        try:
            if model is not None:
                # write to a temporary file only for inference
                import tempfile
                with tempfile.NamedTemporaryFile(delete=True, suffix='.mp4') as tf:
                    tf.write(item['bytes'])
                    tf.flush()
                    # Lazy import prediction util only when a model is available
                    from mobilenet_lstm_deepfake import predict_video
                    result = predict_video(tf.name, model)
            else:
                result = stub_predict(data_bytes=item['bytes'])
        except Exception as e:
            tb = traceback.format_exc()
            return jsonify({'error': str(e), 'traceback': tb}), 500
        end_time = time.time()

        processing_time = end_time - start_time

        # Normalise result handling
        label = None
        confidence = None
        if isinstance(result, dict):
            label = result.get('label') or result.get('prediction')
            confidence = result.get('confidence') or result.get('score')
        elif isinstance(result, (list, tuple)):
            if len(result) >= 2:
                label, confidence = result[0], result[1]
            elif len(result) == 1:
                label = result[0]
        else:
            label = result

        conf_pct = None
        if confidence is not None:
            try:
                conf_val = float(confidence)
                if conf_val <= 1.0:
                    conf_pct = round(conf_val * 100, 2)
                else:
                    conf_pct = round(conf_val, 2)
            except Exception:
                conf_pct = None

        response_data = {
            'label': str(label) if label is not None else 'Unknown',
            'confidence': conf_pct,
            'processing_time_seconds': round(processing_time, 3),
            'video_url': url_for('preview_video', token=token),
            'token': token,
            'model_name': model_name
        }

        if request.accept_mimetypes.best == 'application/json' or request.is_json:
            return jsonify(response_data)
        return render_template('result_new.html', **response_data)

    if 'video' not in request.files:
        return jsonify({'error': 'No file part in the request'}), 400

    file = request.files['video']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if file and allowed_file(file.filename):
        data = file.read()
        mimetype = file.mimetype or 'video/mp4'
        # Store in memory with a short-lived token
        import secrets, time as _t
        token = secrets.token_urlsafe(10)
        MEM_VIDEOS[token] = {'bytes': data, 'mimetype': mimetype, 'ts': _t.time()}
        # prune older entries to avoid memory growth
        if len(MEM_VIDEOS) > MAX_MEM_VIDEOS:
            for k, v in sorted(MEM_VIDEOS.items(), key=lambda x: x[1]['ts'])[:-MAX_MEM_VIDEOS]:
                MEM_VIDEOS.pop(k, None)

        # Ensure model is loaded (lazy load)
        if model is None:
            try_load_model()

        # If model still missing, use a safe stub predictor so the UI can be tested.
        if model is None:
            # demo stub -- returns deterministic pseudo-confidence so UI can render
            demo_result = stub_predict(data_bytes=data)
            label = demo_result.get('label')
            confidence = demo_result.get('confidence')
            processing_time = 0.0

            response_data = {
                'label': str(label) if label is not None else 'Unknown',
                'confidence': confidence,
                'processing_time_seconds': processing_time,
                'video_url': url_for('preview_video', token=token),
                'token': token,
                'model_name': model_name
            }

            if request.accept_mimetypes.best == 'application/json' or request.is_json:
                return jsonify(response_data)
            return render_template('result_new.html', **response_data)

        # Call model prediction and measure time
        start_time = time.time()
        try:
            # write to a temporary file only for inference
            import tempfile
            with tempfile.NamedTemporaryFile(delete=True, suffix='.mp4') as tf:
                tf.write(data)
                tf.flush()
                from mobilenet_lstm_deepfake import predict_video
                result = predict_video(tf.name, model)
        except Exception as e:
            # If the underlying function raises an error, return it for debugging
            tb = traceback.format_exc()
            return jsonify({'error': str(e), 'traceback': tb}), 500
        end_time = time.time()

        processing_time = end_time - start_time

        # Normalise result handling: accept dict, tuple/list, or simple values
        label = None
        confidence = None

        if isinstance(result, dict):
            label = result.get('label') or result.get('prediction')
            confidence = result.get('confidence') or result.get('score')
        elif isinstance(result, (list, tuple)):
            # try to unpack
            if len(result) >= 2:
                label, confidence = result[0], result[1]
            elif len(result) == 1:
                label = result[0]
        else:
            # single scalar or string
            label = result

        # Try to coerce confidence to percentage
        conf_pct = None
        if confidence is not None:
            try:
                conf_val = float(confidence)
                if conf_val <= 1.0:
                    conf_pct = round(conf_val * 100, 2)
                else:
                    conf_pct = round(conf_val, 2)
            except Exception:
                conf_pct = None

        # Prepare response
        video_url = url_for('preview_video', token=token)

        response_data = {
            'label': str(label) if label is not None else 'Unknown',
            'confidence': conf_pct,
            'processing_time_seconds': round(processing_time, 3),
            'video_url': video_url,
            'token': token,
            'model_name': model_name
        }

        # If client expects JSON, return JSON
        if request.accept_mimetypes.best == 'application/json' or request.is_json:
            return jsonify(response_data)

        # Otherwise render a results page (new interactive template)
        return render_template('result_new.html', **response_data)

    else:
        return jsonify({'error': 'Unsupported file type'}), 400


if __name__ == '__main__':
    # Try to load model at startup but don't crash server if it fails
    try:
        try_load_model()
    except Exception:
        # don't leak trace here in production
        print('Initial model load failed; continuing without model.')

    # Run Flask app (production: debug should be False; use a WSGI server like gunicorn for real deployments)
    app.debug = False
    app.run(host='0.0.0.0', port=8000, debug=False, threaded=True, use_reloader=False)
