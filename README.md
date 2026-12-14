# Lab 9: Person detection on ESP32 with the laptop camera

The laptop camera takes a picture, the laptop shrinks it to 96 × 96 grayscale and sends it to the ESP32 over USB. The ESP32 runs the int8 person detection model, turns on the LED (GPIO 2) when it sees a person, and sends the score back to the laptop screen.

## Files

| File | What it is |
| --- | --- |
| `lab9_person_esp32/lab9_person_esp32.ino` | ESP32 sketch: receives the image, runs the model, LED, sends the score |
| `lab9_person_esp32/person_detect_model_data.cpp` | The int8 person detection model as a C array (300,568 bytes) |
| `lab9_camera.py` | Laptop program: webcam → 96 × 96 grayscale → ESP32 → live display + test log |
| `person_detect.tflite` | The same model as a file (300,568 bytes) |
| `person_detect_laptop.tflite` | Copy the laptop's TensorFlow can open (for `--simulate` only) |
| `results/` | Created when you test: saved scenes, `observations.csv`, `observations.md` |

## Steps

1. **Upload the sketch.** Open `lab9_person_esp32.ino` in Arduino IDE. Board: **ESP32 Dev Module**. Pick the COM port and click Upload.
2. **Close the Serial Monitor** (only one program can use the COM port).
3. **Run the laptop program:**

   ```
   python lab9_camera.py
   ```

   It finds the ESP32 port by itself. If not: `python lab9_camera.py --port COM5`.
4. The terminal prints the **READY line**: model size, tensor arena size and arena used. Write these down (task 5).
5. A camera window opens with **Person / No person**, the score, the inference time and the LED state.
6. **Test 10+ scenes.** Set up each scene, wait for the score to settle, then press its key to save it:

   | Key | Scene | Correct answer |
   | --- | --- | --- |
   | 1 | Person near | Person |
   | 2 | Person far | Person |
   | 3 | Partial person (half the face / only a shoulder) | Person |
   | 4 | Empty scene | No person |
   | 5 | Photo of a person (on your phone) | No person (it is not a real person) |
   | 6 | Low light, person in view | Person |

   Do at least 2 of each, or about 12 scenes in total.
7. Press **q**. The table and the accuracy are printed and saved to `results/observations.md`.

## Settings (change in both files if needed)

| Setting | Value | Where |
| --- | --- | --- |
| Baud rate | 921600 | `BAUD` in the sketch and in `lab9_camera.py` |
| Threshold | 0.60 | `THRESHOLD` in the sketch and in `lab9_camera.py` |
| Tensor arena | 100 KB | `kArenaSize` in the sketch |

## Problems

| Problem | Fix |
| --- | --- |
| `No READY line` | Close the Serial Monitor; press the EN/RST button; check the port |
| `short frame` errors | Lower the baud to 460800 in **both** files and upload again |
| `AllocateTensors failed` | Increase `kArenaSize` (e.g. 120 * 1024) |
| `Cannot open the webcam` | Close Zoom/Teams/Camera app, or try `--camera 1` |
| No board yet | `python lab9_camera.py --simulate` runs the same model on the laptop |
