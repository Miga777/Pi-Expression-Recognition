"""Local face expression demo for a desktop or Raspberry Pi."""
import argparse
from collections import Counter, deque
from pathlib import Path
from time import monotonic

from fetch_models import DEFAULT_DIR, MODELS, prepare

# Order for OpenCV Zoo facial_expression_recognition_mobilefacenet_2022july.
LABELS = ("angry", "disgust", "fearful", "happy", "neutral", "sad", "surprised")


def smooth(history, label, score):
    history.append((label, score))
    winner, count = Counter(name for name, _ in history).most_common(1)[0]
    if count < 3:
        return label, score
    return winner, sum(s for name, s in history if name == winner) / count


def bounds(box, width, height):
    x, y, w, h = map(int, box[:4])
    dx, dy = int(w * 0.2), int(h * 0.2)
    left, top = max(0, x - dx), max(0, y - dy)
    right, bottom = min(width, x + w + dx), min(height, y + h + dy)
    if right - left > 30 and bottom - top > 30:
        return left, top, right, bottom
    return None


def open_oled():
    try:
        from luma.core.interface.serial import i2c
        from luma.core.render import canvas
        from luma.oled.device import ssd1306
        device = ssd1306(i2c(port=1, address=0x3C), width=128, height=64)
        return device, canvas
    except Exception as exc:
        print(f"OLED unavailable, continuing on screen: {exc}")
        return None


def predict(cv2, np, net, crop):
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    blob = cv2.dnn.blobFromImage(enhanced, 1 / 127.5, (112, 112),
                                (127.5, 127.5, 127.5), swapRB=True)
    net.setInput(blob)
    logits = net.forward().reshape(-1)
    if logits.size != len(LABELS) or not np.isfinite(logits).all():
        raise ValueError("Expected seven finite expression scores")
    weights = np.exp(logits - logits.max())
    idx = int(weights.argmax())
    return LABELS[idx], float(weights[idx] / weights.sum() * 100)


def run(args):
    import cv2
    import numpy as np

    prepare(args.models, check_only=True)
    face, expression = [str(args.models / item[1]) for item in MODELS]
    width, height = map(int, args.size.split('x'))
    detector = cv2.FaceDetectorYN.create(face, "", (width, height), 0.85, 0.3, 1)
    net = cv2.dnn.readNetFromONNX(expression)
    if args.self_test:
        dummy = np.zeros((height, width, 3), dtype=np.uint8)
        detector.detect(dummy)
        predict(cv2, np, net, dummy[:112, :112])
        print("Both networks passed the synthetic input check.")
        return
    oled = open_oled() if args.oled else None
    last_update = 0.0
    history = deque(maxlen=5)
    cap = cv2.VideoCapture(args.camera)
    try:
        if not cap.isOpened():
            raise RuntimeError("Cannot open camera. Check --camera and access permissions.")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Camera stopped delivering frames")
            h, w = frame.shape[:2]
            detector.setInputSize((w, h))
            _, faces = detector.detect(frame)
            box = bounds(faces[0], w, h) if faces is not None and len(faces) else None
            if box:
                x, y, right, bottom = box
                result = predict(cv2, np, net, frame[y:bottom, x:right])
                label, score = smooth(history, *result)
                color = (0, 255, 0) if score > 70 else (0, 165, 255)
                cv2.rectangle(frame, (x, y), (right - 1, bottom - 1), color, 2)
                if y >= 15:
                    cv2.rectangle(frame, (x, y-13), (right-1, y-6), (60, 60, 60), -1)
                    cv2.rectangle(frame, (x, y-13), (x+int((right-x-1)*score/100), y-6), color, -1)
            else:
                history.clear()
                label, score = "No Face", 0.0
            if oled and monotonic() - last_update >= 0.3:
                device, canvas = oled
                try:
                    with canvas(device) as draw:
                        draw.text((5, 5), "Expression:", fill="white")
                        draw.text((5, 25), label, fill="white")
                        draw.text((5, 45), f"Score: {score:.0f}%", fill="white")
                    last_update = monotonic()
                except Exception as exc:
                    print(f"OLED disabled: {exc}")
                    oled = None
            cv2.putText(frame, f"{label} {score:.1f}%", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("Expression Recognition", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument('--size', choices=['320x240', '640x480'], default='640x480')
    parser.add_argument("--oled", action="store_true")
    parser.add_argument("--self-test", action="store_true", help="Run networks without a camera")
    run(parser.parse_args())

