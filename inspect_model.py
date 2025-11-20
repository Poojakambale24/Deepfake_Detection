import h5py
import traceback
import os

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'mobilenet_lstm_best.h5')
print('Inspecting model file:', MODEL_PATH)

if not os.path.exists(MODEL_PATH):
    print('Model file not found at', MODEL_PATH)
    raise SystemExit(1)

# 1) Try to open with h5py and list top-level keys
try:
    with h5py.File(MODEL_PATH, 'r') as f:
        print('HDF5 file opened. Top-level keys:')
        for k in f.keys():
            print(' -', k)
        # print attributes of root
        print('Root attrs:')
        for a in f.attrs:
            print('   ', a, ':', f.attrs[a])
except Exception as e:
    print('h5py failed to open the file:')
    traceback.print_exc()

# 2) Try to load with Keras
try:
    print('\nAttempting to load with tensorflow.keras.models.load_model...')
    from tensorflow.keras.models import load_model
    m = load_model(MODEL_PATH, compile=False)
    print('Model loaded successfully. Summary:')
    m.summary()
except Exception:
    print('Keras load_model failed:')
    traceback.print_exc()

print('\nDone')
