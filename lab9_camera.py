"""Lab 9: laptop side of person detection on ESP32.

Captures webcam frames, turns each into 96 x 96 grayscale, sends it to the ESP32
over serial, and shows the live image with the score and decision the ESP32 returns.

Run:
    python lab9_camera.py                 # auto-find the ESP32 port
    python lab9_camera.py --port COM5     # or name the port
    python lab9_camera.py --simulate      # no board: run the same model on the laptop

Keys in the camera window:
    1 person near   2 person far   3 partial person
    4 empty scene   5 photo of a person   6 low light
        -> saves that frame as one test scene (results/ folder)
    r   print the observation table and accuracy
    q   quit (also prints the table)
"""
import argparse
import csv
import os
import sys
import time

import cv2
import numpy as np

BAUD = 921600            # must match BAUD in the ESP32 sketch
IMG = 96                 # model input is 96 x 96 grayscale
SYNC = bytes([0xA5, 0x5A])
THRESHOLD = 0.60         # must match THRESHOLD in the ESP32 sketch
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")

# key -> (scene name, what a correct answer is)
# A photo of a person is not a real person in the room, so the correct answer is NO_PERSON.
SCENES = {
    ord("1"): ("Person near", "PERSON"),
    ord("2"): ("Person far", "PERSON"),
    ord("3"): ("Partial person", "PERSON"),
    ord("4"): ("Empty scene", "NO_PERSON"),
    ord("5"): ("Photo of a person", "NO_PERSON"),
    ord("6"): ("Low light (person)", "PERSON"),
}


# ---------------------------------------------------------------- preprocessing
def to_model_input(frame_bgr):
    """Centre-crop to a square, convert to grayscale, resize to 96 x 96 (uint8)."""
    h, w = frame_bgr.shape[:2]
    side = min(h, w)
    y0, x0 = (h - side) // 2, (w - side) // 2
    square = frame_bgr[y0:y0 + side, x0:x0 + side]
    gray = cv2.cvtColor(square, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (IMG, IMG), interpolation=cv2.INTER_AREA)
    return small, (x0, y0, side)


# ---------------------------------------------------------------- ESP32 link
class Esp32:
    def __init__(self, port, baud):
        import serial
        self.ser = serial.Serial(port, baud, timeout=3)
        self.info = ""
        print(f"Opened {port} at {baud} baud, waiting for the ESP32 to start...")
        deadline = time.time() + 8
        asked = False
        while time.time() < deadline:
            line = self.ser.readline().decode(errors="ignore").strip()
            if line.startswith("READY"):
                self.info = line
                break
            if line.startswith("ERROR"):
                sys.exit(f"ESP32 says: {line}")
            if not asked and time.time() > deadline - 5:
                self.ser.write(b"I")       # board did not reset: ask for the info line
                asked = True
        if not self.info:
            sys.exit("No READY line from the ESP32. Check the port, the baud rate and that the sketch is uploaded.")
        print("ESP32:", self.info)

    def classify(self, img96):
        self.ser.reset_input_buffer()
        self.ser.write(SYNC + img96.tobytes())
        deadline = time.time() + 5
        while time.time() < deadline:
            line = self.ser.readline().decode(errors="ignore").strip()
            if line.startswith("RES,"):
                _, person, no_person, decision, us, led = line.split(",")
                return float(person), float(no_person), decision, int(us), int(led)
            if line.startswith("ERROR"):
                print("ESP32:", line)
                return None
        print("No reply from the ESP32 (timeout)")
        return None


class LaptopModel:
    """Same model and same int8 input, run on the laptop (for testing without the board)."""

    def __init__(self):
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        import warnings
        warnings.filterwarnings("ignore")
        import tensorflow as tf
        path = os.path.join(HERE, "person_detect_laptop.tflite")
        self.it = tf.lite.Interpreter(model_path=path)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]
        self.info = f"SIMULATED on laptop,model_bytes={os.path.getsize(os.path.join(HERE, 'person_detect.tflite'))}"

    def classify(self, img96):
        x = (img96.astype(np.int16) - 128).astype(np.int8).reshape(1, IMG, IMG, 1)
        t0 = time.perf_counter()
        self.it.set_tensor(self.inp["index"], x)
        self.it.invoke()
        us = int((time.perf_counter() - t0) * 1e6)
        q = self.it.get_tensor(self.out["index"])[0].astype(np.float32)
        scale, zp = self.out["quantization"]
        no_person, person = (q - zp) * scale
        decision = "PERSON" if person >= THRESHOLD else "NO_PERSON"
        return float(person), float(no_person), decision, us, int(decision == "PERSON")


def find_port():
    from serial.tools import list_ports
    ports = list(list_ports.comports())
    for p in ports:
        text = f"{p.description} {p.hwid}".upper()
        if any(k in text for k in ("CP210", "CH340", "CH910", "USB SERIAL", "USB-SERIAL", "UART")):
            return p.device
    if len(ports) == 1:
        return ports[0].device
    sys.exit("Could not find the ESP32 port. Ports seen: "
             + (", ".join(p.device for p in ports) or "none") + ". Use --port COMx.")


# ---------------------------------------------------------------- display
def draw(frame, crop, img96, result, rtt_ms, fps, mode):
    x0, y0, side = crop
    view = frame.copy()
    if result:
        person, no_person, decision, us, led = result
        color = (0, 200, 0) if decision == "PERSON" else (0, 0, 230)
        label = "Person" if decision == "PERSON" else "No person"
    else:
        person, us, led, color, label = 0.0, 0, 0, (128, 128, 128), "no reply"
    cv2.rectangle(view, (x0, y0), (x0 + side, y0 + side), color, 2)
    cv2.rectangle(view, (0, 0), (view.shape[1], 96), (0, 0, 0), -1)
    cv2.putText(view, f"{label}   score {person:.2f}", (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3)
    cv2.putText(view, f"{mode} | inference {us / 1000:.0f} ms | round trip {rtt_ms:.0f} ms | {fps:.1f} fps | LED {'ON' if led else 'off'}",
                (10, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.putText(view, "1 near 2 far 3 partial 4 empty 5 photo 6 low light = save scene | r table | q quit",
                (10, view.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    # what the model actually sees, enlarged 2x, top right
    seen = cv2.cvtColor(cv2.resize(img96, (192, 192), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    h, w = view.shape[:2]
    if w > 220 and h > 300:
        view[100:292, w - 200:w - 8] = seen
        cv2.putText(view, "model input 96x96", (w - 200, 310), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return view


# ---------------------------------------------------------------- scene log
CSV_PATH = os.path.join(RESULTS, "observations.csv")
FIELDS = ["scene_no", "scene", "expected", "person_score", "decision", "correct", "inference_ms", "image"]


def save_scene(key, frame, img96, result):
    os.makedirs(RESULTS, exist_ok=True)
    rows = read_rows()
    n = len(rows) + 1
    name, expected = SCENES[key]
    person, _, decision, us, _ = result
    tag = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    img_name = f"scene{n:02d}_{tag}.jpg"
    cv2.imwrite(os.path.join(RESULTS, img_name), frame)
    cv2.imwrite(os.path.join(RESULTS, f"scene{n:02d}_{tag}_96.png"), img96)
    row = {"scene_no": n, "scene": name, "expected": expected, "person_score": f"{person:.3f}",
           "decision": decision, "correct": "yes" if decision == expected else "NO",
           "inference_ms": f"{us / 1000:.1f}", "image": img_name}
    new = not os.path.exists(CSV_PATH)
    with open(CSV_PATH, "a", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    print(f"Saved scene {n}: {name} -> {decision} (score {person:.2f}) {'correct' if row['correct'] == 'yes' else 'WRONG'}")


def read_rows():
    if not os.path.exists(CSV_PATH):
        return []
    with open(CSV_PATH, newline="") as f:
        return list(csv.DictReader(f))


def report(info, inf_times):
    rows = read_rows()
    lines = ["# Lab 9 observation table", ""]
    if info:
        lines += [f"Board info: `{info}`", ""]
    if inf_times:
        lines += [f"Inference time: mean {np.mean(inf_times) / 1000:.1f} ms over {len(inf_times)} frames "
                  f"(min {min(inf_times) / 1000:.1f}, max {max(inf_times) / 1000:.1f})", ""]
    if rows:
        lines += ["| # | Scene | Expected | Person score | ESP32 decision | Correct |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for r in rows:
            lines.append(f"| {r['scene_no']} | {r['scene']} | {r['expected']} | {r['person_score']} | {r['decision']} | {r['correct']} |")
        ok = sum(r["correct"] == "yes" for r in rows)
        lines += ["", f"Accuracy: {ok}/{len(rows)} = {100 * ok / len(rows):.0f}%"]
    else:
        lines.append("No scenes saved yet (press 1-6 in the camera window).")
    text = "\n".join(lines)
    print("\n" + text + "\n")
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "observations.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", help="serial port, e.g. COM5 (default: auto)")
    ap.add_argument("--baud", type=int, default=BAUD)
    ap.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    ap.add_argument("--simulate", action="store_true", help="run the model on the laptop, no ESP32")
    ap.add_argument("--image", help="classify one image file instead of the webcam, then exit")
    args = ap.parse_args()

    backend = LaptopModel() if args.simulate else Esp32(args.port or find_port(), args.baud)
    mode = "LAPTOP SIMULATION" if args.simulate else "ESP32"
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "esp32_info.txt"), "w") as f:
        f.write(backend.info + "\n")

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            sys.exit(f"Cannot read {args.image}")
        img96, _ = to_model_input(frame)
        r = backend.classify(img96)
        print(f"{os.path.basename(args.image)}: person score {r[0]:.3f} -> {r[2]} ({mode}, {r[3] / 1000:.1f} ms)")
        return

    cam = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(args.camera)
    if not cam.isOpened():
        sys.exit("Cannot open the webcam. Close other apps using it, or try --camera 1.")
    inf_times, fps, t_last = [], 0.0, time.time()
    try:
        while True:
            ok, frame = cam.read()
            if not ok:
                print("Camera frame failed")
                break
            img96, crop = to_model_input(frame)
            t0 = time.time()
            result = backend.classify(img96)
            rtt_ms = (time.time() - t0) * 1000
            if result:
                inf_times.append(result[3])
            now = time.time()
            fps = 0.8 * fps + 0.2 / max(now - t_last, 1e-3)
            t_last = now
            cv2.imshow("Lab 9 - Person detection on ESP32", draw(frame, crop, img96, result, rtt_ms, fps, mode))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                report(backend.info, inf_times)
            if key in SCENES and result:
                save_scene(key, frame, img96, result)
    finally:
        cam.release()
        cv2.destroyAllWindows()
        report(backend.info, inf_times)


if __name__ == "__main__":
    main()
