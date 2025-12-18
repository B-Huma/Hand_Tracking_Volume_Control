import cv2
import mediapipe as mp
import numpy as np
import math
from pycaw.pycaw import AudioUtilities

# mediapipe elleri başlat
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)

# hoparlör kontrolü
device = AudioUtilities.GetSpeakers()
volume = device.EndpointVolume  # IAudioEndpointVolume

#ölçtüğüm parmak aralığım
MIN_DIST = 15
MAX_DIST = 120  

cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()
    if not success:
        break

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:  #eller bulunduysa el noktalarını ve parmak çizgilerini çiz
        for handLms in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)

            h, w, _ = img.shape
            landmarks = []
            for idx, lm in enumerate(handLms.landmark):
                cx, cy = int(lm.x * w), int(lm.y * h)
                landmarks.append((idx, cx, cy))

            x1, y1 = landmarks[4][1], landmarks[4][2]   # baş parmak ucu
            x2, y2 = landmarks[8][1], landmarks[8][2]   # işaret parmağı ucu
            length = math.hypot(x2 - x1, y2 - y1) #iki parmak ucu arasındaki mesafe

            # çizimler
            cv2.circle(img, (x1, y1), 10, (255, 0, 0), cv2.FILLED)
            cv2.circle(img, (x2, y2), 10, (255, 0, 0), cv2.FILLED)
            cv2.line(img, (x1, y1), (x2, y2), (255, 0, 255), 2)

            # mesafeyi ses seviyesine dönüştürme
            length_clamped = max(MIN_DIST, min(MAX_DIST, length))
            vol_scalar = float(np.interp(length_clamped, [MIN_DIST, MAX_DIST], [0.0, 1.0]))

            # windows ses seviyesini ayarla
            volume.SetMasterVolumeLevelScalar(vol_scalar, None)

            # ses seviyesini al
            real_scalar = float(volume.GetMasterVolumeLevelScalar())
            real_percent = int(real_scalar * 100)

            # ekran bilgileri
            cv2.putText(img, f"Device: {device.FriendlyName}", (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            cv2.putText(img, f"Dist:{int(length)}  Set:{int(vol_scalar*100)}%  Real:{real_percent}%",
                        (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

            cv2.rectangle(img, (50, 100), (85, 400), (0, 255, 0), 2)
            bar_y = int(400 - (real_percent * 3))
            cv2.rectangle(img, (50, bar_y), (85, 400), (0, 255, 0), cv2.FILLED)

            break  

    cv2.imshow("Hand Volume Control", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
