import argparse
import os
import sys
import cv2

CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
detector = cv2.CascadeClassifier(CASCADE_PATH)

def detectar_cara(frame):
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    caras = detector.detectMultiScale(gris, scaleFactor=1.05, minNeighbors=6, minSize=(60, 60))
    if len(caras) == 0:
        return None
    return sorted(caras, key=lambda c: c[2] * c[3], reverse=True)[0]

def suavizar_bbox(anterior, nuevo, alpha=0.6):
    if anterior is None:
        return nuevo
    return tuple(int(anterior[i] * (1 - alpha) + nuevo[i] * alpha) for i in range(4))

def aplicar_blur_fuerte(frame, bbox):
    x, y, w, h = bbox
    margen = int(max(w, h) * 0.25)
    x1 = max(0, x - margen)
    y1 = max(0, y - margen)
    x2 = min(frame.shape[1], x + w + margen)
    y2 = min(frame.shape[0], y + h + margen)
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return frame
    pequeño = cv2.resize(roi, (12, 12), interpolation=cv2.INTER_LINEAR)
    pixelado = cv2.resize(pequeño, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
    blur1 = cv2.GaussianBlur(pixelado, (99, 99), 0)
    blur2 = cv2.GaussianBlur(blur1, (99, 99), 0)
    frame[y1:y2, x1:x2] = blur2
    return frame

def modo_webcam():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] No se pudo abrir la webcam.")
        sys.exit(1)

    bbox_suave = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        cara = detectar_cara(frame)
        if cara is not None:
            bbox_suave = suavizar_bbox(bbox_suave, cara)

        if bbox_suave is not None:
            frame = aplicar_blur_fuerte(frame, bbox_suave)

        cv2.putText(frame, "Q = salir", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.imshow("Blur Rostro", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

def modo_video(ruta_entrada):
    if not os.path.exists(ruta_entrada):
        print(f"[ERROR] Archivo no encontrado: {ruta_entrada}")
        sys.exit(1)

    base, ext = os.path.splitext(ruta_entrada)
    ruta_salida = f"{base}_blur{ext}"

    cap = cv2.VideoCapture(ruta_entrada)
    fps = cap.get(cv2.CAP_PROP_FPS)
    ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(ruta_salida, fourcc, fps, (ancho, alto))

    bbox_suave = None
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1
        cara = detectar_cara(frame)
        if cara is not None:
            bbox_suave = suavizar_bbox(bbox_suave, cara)
        if bbox_suave is not None:
            frame = aplicar_blur_fuerte(frame, bbox_suave)
        out.write(frame)
        if frame_count % 30 == 0:
            pct = (frame_count / total * 100) if total > 0 else 0
            print(f"  -> {frame_count}/{total} ({pct:.0f}%)", end="\r")

    cap.release()
    out.release()
    print(f"\n[LISTO] Guardado en: {ruta_salida}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, default=None)
    args = parser.parse_args()
    if args.video:
        modo_video(args.video)
    else:
        modo_webcam()
