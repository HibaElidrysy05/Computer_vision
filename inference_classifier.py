"""
inference_classifier.py — Version standalone (sans site web)
Utilisez app.py pour la version site local complète.
"""
import pickle
import cv2
import mediapipe as mp
import numpy as np
import time
from collections import deque

CONFIRMATION_FRAMES = 20
COOLDOWN_SECONDS    = 1.0
SPACE_LABEL         = "_"
WINDOW_NAME         = "Sign Language Reader"

model_dict = pickle.load(open('./models/model.p', 'rb'))
MODEL      = model_dict['model']

mp_hands          = mp.solutions.hands
mp_drawing        = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1,
                       min_detection_confidence=0.5, min_tracking_confidence=0.5)

FONT     = cv2.FONT_HERSHEY_DUPLEX
BG_COLOR = (15, 15, 15)
ACCENT   = (0, 220, 130)
TEXT_W   = (240, 240, 240)
TEXT_DIM = (140, 140, 140)
BAR_BG   = (40, 40, 40)

sentence        = ""
current_word    = ""
stable_count    = 0
confirmed_letter= None
last_confirmed_time = 0
last_prediction = None


def draw_ui(frame, H, W, prediction, stable_ratio, sentence, current_word):
    bar_h = 80
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (W, bar_h), BG_COLOR, -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    letter_display = prediction if prediction else "—"
    cv2.putText(frame, letter_display, (18, 62), FONT, 2.2, ACCENT, 3, cv2.LINE_AA)

    label_txt = "SPACE" if prediction == SPACE_LABEL else ("Detecting…" if prediction else "No hand")
    cv2.putText(frame, label_txt, (90, 35), FONT, 0.55, TEXT_DIM, 1, cv2.LINE_AA)

    bar_x1, bar_y1 = 90, 48
    bar_x2, bar_y2 = W - 20, 62
    cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), BAR_BG, -1)
    fill_w = int((bar_x2 - bar_x1) * stable_ratio)
    if fill_w > 0:
        color = ACCENT if stable_ratio < 1.0 else (255, 255, 255)
        cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x1 + fill_w, bar_y2), color, -1)
    cv2.putText(frame, f"{int(stable_ratio*100)}%", (bar_x2 + 4, bar_y2 - 2),
                FONT, 0.4, TEXT_DIM, 1, cv2.LINE_AA)

    bot_y = H - 100
    overlay2 = frame.copy()
    cv2.rectangle(overlay2, (0, bot_y), (W, H), BG_COLOR, -1)
    cv2.addWeighted(overlay2, 0.82, frame, 0.18, 0, frame)

    cursor = "|" if int(time.time() * 2) % 2 == 0 else " "
    word_txt = f"Mot : {current_word}{cursor}"
    cv2.putText(frame, word_txt, (14, bot_y + 32), FONT, 0.75, TEXT_W, 1, cv2.LINE_AA)

    display_sentence = sentence[-60:] if len(sentence) > 60 else sentence
    if len(sentence) > 60:
        display_sentence = "…" + display_sentence
    cv2.putText(frame, f"\"{display_sentence}\"", (14, bot_y + 68),
                FONT, 0.62, TEXT_DIM, 1, cv2.LINE_AA)

    help_lines = ["[Q] Quitter", "[R] Reset tout", "[DEL] Effacer lettre"]
    for i, hl in enumerate(help_lines):
        cv2.putText(frame, hl, (W - 170, bar_h + 20 + i * 20),
                    FONT, 0.38, TEXT_DIM, 1, cv2.LINE_AA)


cap = cv2.VideoCapture(0)
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
print("Sign Language Reader — Q:quitter  R:reset  DEL:effacer")

while True:
    data_aux, x_, y_ = [], [], []
    ret, frame = cap.read()
    if not ret:
        break

    frame     = cv2.flip(frame, 1)
    H, W, _   = frame.shape
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results   = hands.process(frame_rgb)
    prediction = None

    if results.multi_hand_landmarks:
        lms = results.multi_hand_landmarks[0]
        mp_drawing.draw_landmarks(frame, lms, mp_hands.HAND_CONNECTIONS,
            mp_drawing_styles.get_default_hand_landmarks_style(),
            mp_drawing_styles.get_default_hand_connections_style())

        for lm in lms.landmark:
            x_.append(lm.x); y_.append(lm.y)
        for lm in lms.landmark:
            data_aux.append(lm.x - min(x_))
            data_aux.append(lm.y - min(y_))

        if len(data_aux) == 42:
            prediction = MODEL.predict([np.asarray(data_aux)])[0]
            x1 = max(0, int(min(x_) * W) - 10)
            y1 = max(0, int(min(y_) * H) - 10)
            x2 = min(W, int(max(x_) * W) + 10)
            y2 = min(H, int(max(y_) * H) + 10)
            col = (80, 220, 120) if prediction != SPACE_LABEL else (80, 180, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
            cv2.putText(frame, prediction if prediction != SPACE_LABEL else 'SPACE',
                        (x1, y1 - 10), FONT, 1.0, col, 2, cv2.LINE_AA)

    now = time.time()
    if prediction and prediction == last_prediction:
        stable_count += 1
    else:
        stable_count = 0
    last_prediction = prediction
    stable_ratio = min(stable_count / CONFIRMATION_FRAMES, 1.0)

    if (stable_count >= CONFIRMATION_FRAMES
            and (now - last_confirmed_time) >= COOLDOWN_SECONDS
            and prediction != confirmed_letter):
        confirmed_letter    = prediction
        last_confirmed_time = now
        stable_count        = 0
        if prediction == SPACE_LABEL:
            if current_word:
                sentence += current_word + " "
                print(f"  [ESPACE] mot : '{current_word}'  | phrase : '{sentence.strip()}'")
                current_word = ""
        else:
            current_word += prediction
            print(f"  [+] '{prediction}'  mot : '{current_word}'")

    draw_ui(frame, H, W, prediction, stable_ratio, sentence, current_word)
    cv2.imshow(WINDOW_NAME, frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('r'):
        sentence = current_word = ""
        confirmed_letter = None
        stable_count = 0
        print("  [RESET]")
    elif key in (8, 127):
        if current_word:
            current_word = current_word[:-1]
        elif sentence:
            parts = sentence.rstrip().rsplit(' ', 1)
            sentence     = parts[0] + " " if len(parts) > 1 else ""
            current_word = parts[-1] if len(parts) > 1 else parts[0]

cap.release()
cv2.destroyAllWindows()
print("\nPhrase finale :", (sentence + current_word).strip())
