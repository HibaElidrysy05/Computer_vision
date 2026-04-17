"""
Sign Language Reader — Serveur Flask
Fonctionnalités :
  - Page principale : détection en temps réel via webcam (WebSocket)
  - Page dictionnaire : entrer une lettre/mot → voir le signe correspondant
  - API : prédiction sur frame base64
"""

import os
import pickle
import base64
import time
import threading
import numpy as np
import cv2
import mediapipe as mp
from flask import Flask, render_template, jsonify, request
from flask_socketio import SocketIO, emit

# ─────────────────────────────────────────────────────────────
#  INIT
# ─────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config['SECRET_KEY'] = 'slr-secret-2024'
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'model.p')
model_dict = pickle.load(open(MODEL_PATH, 'rb'))
MODEL      = model_dict['model']
CLASSES    = list(MODEL.classes_)

SPACE_LABEL       = '_'
CONFIRMATION_FRAMES = 20
COOLDOWN_SECONDS    = 1.0

mp_hands          = mp.solutions.hands
mp_drawing        = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands_proc = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ─────────────────────────────────────────────────────────────
#  ÉTAT PARTAGÉ (par session SocketIO)
# ─────────────────────────────────────────────────────────────
sessions = {}   # sid -> state dict

def new_state():
    return {
        'sentence':    '',
        'current_word': '',
        'stable_count': 0,
        'last_pred':    None,
        'confirmed':    None,
        'last_time':    0.0,
    }

# ─────────────────────────────────────────────────────────────
#  TRAITEMENT D'UNE FRAME
# ─────────────────────────────────────────────────────────────
def process_frame(frame_bgr, state):
    """
    Prend une frame BGR, retourne :
      - frame annotée (BGR)
      - dict résultat {prediction, stable_ratio, sentence, current_word, new_letter}
    """
    data_aux, x_, y_ = [], [], []
    H, W, _           = frame_bgr.shape
    frame_rgb          = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    results            = hands_proc.process(frame_rgb)

    prediction  = None
    new_letter  = None

    if results.multi_hand_landmarks:
        lms = results.multi_hand_landmarks[0]

        mp_drawing.draw_landmarks(
            frame_bgr, lms, mp_hands.HAND_CONNECTIONS,
            mp_drawing_styles.get_default_hand_landmarks_style(),
            mp_drawing_styles.get_default_hand_connections_style()
        )

        for lm in lms.landmark:
            x_.append(lm.x); y_.append(lm.y)

        for lm in lms.landmark:
            data_aux.append(lm.x - min(x_))
            data_aux.append(lm.y - min(y_))

        if len(data_aux) == 42:
            prediction = MODEL.predict([np.asarray(data_aux)])[0]

            x1 = max(0, int(min(x_) * W) - 12)
            y1 = max(0, int(min(y_) * H) - 12)
            x2 = min(W, int(max(x_) * W) + 12)
            y2 = min(H, int(max(y_) * H) + 12)

            col = (80, 220, 120) if prediction != SPACE_LABEL else (80, 180, 255)
            cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), col, 2)
            label_txt = prediction if prediction != SPACE_LABEL else 'SPACE'
            cv2.putText(frame_bgr, label_txt, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_DUPLEX, 1.0, col, 2, cv2.LINE_AA)

    # ── Stabilisation ────────────────────────────────────────
    now = time.time()
    if prediction and prediction == state['last_pred']:
        state['stable_count'] += 1
    else:
        state['stable_count'] = 0
    state['last_pred'] = prediction

    stable_ratio = min(state['stable_count'] / CONFIRMATION_FRAMES, 1.0)

    if (state['stable_count'] >= CONFIRMATION_FRAMES
            and (now - state['last_time']) >= COOLDOWN_SECONDS
            and prediction != state['confirmed']):

        state['confirmed'] = prediction
        state['last_time'] = now
        state['stable_count'] = 0
        new_letter = prediction

        if prediction == SPACE_LABEL:
            if state['current_word']:
                state['sentence'] += state['current_word'] + ' '
                state['current_word'] = ''
        else:
            state['current_word'] += prediction

        if len(state['sentence']) > 200:
            state['sentence'] = state['sentence'][-200:]

    return frame_bgr, {
        'prediction':   prediction,
        'stable_ratio': round(stable_ratio, 3),
        'sentence':     state['sentence'],
        'current_word': state['current_word'],
        'new_letter':   new_letter,
    }


# ─────────────────────────────────────────────────────────────
#  ROUTES HTML
# ─────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html', classes=CLASSES, space_label=SPACE_LABEL)

@app.route('/dictionary')
def dictionary():
    return render_template('dictionary.html', classes=CLASSES, space_label=SPACE_LABEL)

# ─────────────────────────────────────────────────────────────
#  API REST
# ─────────────────────────────────────────────────────────────
@app.route('/api/classes')
def api_classes():
    return jsonify({'classes': CLASSES, 'space_label': SPACE_LABEL})

@app.route('/api/predict_image', methods=['POST'])
def api_predict_image():
    """Prédit depuis une image base64 (mode dictionnaire — image statique)."""
    data = request.json
    if not data or 'image' not in data:
        return jsonify({'error': 'No image'}), 400

    try:
        img_bytes = base64.b64decode(data['image'].split(',')[-1])
        nparr     = np.frombuffer(img_bytes, np.uint8)
        frame     = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        h_proc = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.4)
        res    = h_proc.process(frame_rgb)
        h_proc.close()

        if not res.multi_hand_landmarks:
            return jsonify({'prediction': None, 'message': 'Aucune main détectée'})

        lms      = res.multi_hand_landmarks[0]
        x_, y_   = [], []
        data_aux = []
        for lm in lms.landmark:
            x_.append(lm.x); y_.append(lm.y)
        for lm in lms.landmark:
            data_aux.append(lm.x - min(x_))
            data_aux.append(lm.y - min(y_))

        pred = MODEL.predict([np.asarray(data_aux)])[0]
        prob = float(max(MODEL.predict_proba([np.asarray(data_aux)])[0]))
        return jsonify({'prediction': pred, 'confidence': round(prob * 100, 1)})

    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ─────────────────────────────────────────────────────────────
#  WEBSOCKET — détection temps réel
# ─────────────────────────────────────────────────────────────
@socketio.on('connect')
def on_connect():
    sessions[request.sid] = new_state()

@socketio.on('disconnect')
def on_disconnect():
    sessions.pop(request.sid, None)

@socketio.on('frame')
def on_frame(data):
    sid = request.sid
    if sid not in sessions:
        sessions[sid] = new_state()

    try:
        img_bytes = base64.b64decode(data['image'].split(',')[-1])
        nparr     = np.frombuffer(img_bytes, np.uint8)
        frame     = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        frame     = cv2.flip(frame, 1)

        annotated, result = process_frame(frame, sessions[sid])

        _, buf   = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 75])
        b64_out  = 'data:image/jpeg;base64,' + base64.b64encode(buf).decode()

        emit('result', {**result, 'annotated': b64_out})

    except Exception as e:
        emit('error', {'message': str(e)})

@socketio.on('reset')
def on_reset():
    sid = request.sid
    sessions[sid] = new_state()
    emit('result', {
        'prediction': None, 'stable_ratio': 0,
        'sentence': '', 'current_word': '', 'new_letter': None,
        'annotated': None
    })

@socketio.on('delete_letter')
def on_delete():
    sid   = request.sid
    state = sessions.get(sid, new_state())
    if state['current_word']:
        state['current_word'] = state['current_word'][:-1]
    elif state['sentence']:
        parts = state['sentence'].rstrip().rsplit(' ', 1)
        state['sentence']     = parts[0] + ' ' if len(parts) > 1 else ''
        state['current_word'] = parts[-1] if len(parts) > 1 else ''
    emit('result', {
        'prediction': state['last_pred'],
        'stable_ratio': 0,
        'sentence': state['sentence'],
        'current_word': state['current_word'],
        'new_letter': None,
        'annotated': None
    })

# ─────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("\n" + "═"*50)
    print("  Sign Language Reader")
    print("  http://localhost:5000")
    print("═"*50 + "\n")
    socketio.run(app, host='0.0.0.0', port=5000, debug=False)
