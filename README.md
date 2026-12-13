# AI-Powered Embedded IoT Tactical Radar Monitoring System

A complete, standalone ESP32-based multi-sensor monitoring system featuring a military phosphor-style **Streamlit** radar command-center dashboard, direct **ESP32-to-Streamlit** HTTP JSON REST communication over a dedicated Wi-Fi Access Point, and an **on-device Decision Tree AI model** compiled directly into the ESP32 firmware.

---

## 1. Project Overview & Architecture

```
+-----------------------------------+         Wi-Fi SoftAP          +----------------------------------+
|        ESP32-WROOM-32 Node        |    SSID: TACTICAL_RADAR       |       Operator Laptop (UI)       |
|                                   |    IP  : 192.168.4.1          |                                  |
|  Sensors:                         | <---------------------------> |  Streamlit Dashboard             |
|   - PIR Motion      (GPIO 27)     |   HTTP JSON REST API (Port 80)|   - Fixed 0-20 cm Radar Scope    |
|   - IR Obstacle     (GPIO 26)     |   - GET  /api/data (~400 ms)  |   - Rotating Sweep (Visual Only) |
|   - HC-SR04 TRIG    (GPIO 5)      |   - GET  /api/health          |   - Sensor Telemetry & History   |
|   - HC-SR04 ECHO    (GPIO 18)     |   - POST /api/fire (250 ms)   |   - On-Device AI Fusion Display  |
|   - Active Buzzer   (GPIO 25)     |                               |   - Manual FIRE Buzzer Control   |
|                                   |                               |                                  |
|  On-Device AI:                    |                               +----------------------------------+
|   - esp32/model/ai_model.h        |
|   - Local Decision Tree Inference |
+-----------------------------------+
```

**Design Principles:**
- **Streamlit is the sole frontend** — no HTML UI is hosted on the ESP32.
- **No cloud services or MQTT** — direct local Wi-Fi AP link only.
- **On-device AI inference** — classification runs directly on the ESP32 in C++ (`esp32/model/ai_model.h`).
- **Fixed 0–20 cm radar display** — concentric rings at `5, 10, 15, 20 cm`. Readings above `20 cm` are marked `OUT OF RADAR RANGE` on the scope while preserving exact cm values in telemetry and charts. Invalid readings are marked `INVALID`, never `0 cm`.
- **Honest geometry** — the hardware does not measure angular bearing; PIR and IR indicators use clearly labeled illustrative perimeter sectors.

---

## 2. Project Structure

```text
.
├── esp32/
│   ├── tactical_radar.ino         # ESP32 firmware (AP, sensors, AI inference, REST API)
│   └── model/
│       └── ai_model.h             # Auto-generated C++ Decision Tree model header
├── dashboard/
│   ├── app.py                     # Military radar Streamlit command center
│   └── requirements.txt           # Python dependencies for dashboard + AI pipeline
├── ai/
│   ├── features.py                # Shared feature preprocessing contract (Python <-> C++)
│   ├── generate_dataset.py        # Synthetic dataset generator (12,000 records)
│   ├── train_model.py             # DecisionTreeClassifier trainer (train/val/test splits)
│   ├── evaluate_model.py          # Synthetic metrics & confusion matrix generator
│   ├── export_model.py            # Exports trained sklearn tree to esp32/model/ai_model.h
│   └── model/                     # Saved .joblib model, config JSON, split CSVs
├── data/
│   └── sensor_data.csv            # Generated synthetic sensor dataset
├── reports/
│   ├── evaluation_report.txt      # Synthetic test evaluation report
│   └── confusion_matrix.png       # Synthetic confusion matrix plot
├── tests/
│   └── test_system.py             # Automated Python, C++ parity, and API contract tests
└── README.md
```

---

## 3. Hardware Wiring & Voltage Safety

### Pin Mapping

| Component | Signal | ESP32 GPIO | Configuration | Notes |
|---|---|---|---|---|
| PIR Sensor (e.g., HC-SR501) | OUT | **GPIO 27** | `INPUT_PULLDOWN` | 3.3 V logic; 30 s startup warmup in firmware |
| IR Obstacle Sensor | OUT | **GPIO 26** | `INPUT_PULLUP` | Configurable `IR_ACTIVE_LOW = true` |
| HC-SR04 Ultrasonic | TRIG | **GPIO 5** | `OUTPUT` | 3.3 V trigger pulse (10 us) works reliably |
| HC-SR04 Ultrasonic | ECHO | **GPIO 18** | `INPUT` | **MUST use 5 V -> 3.3 V voltage divider** |
| Active Buzzer | + / SIG | **GPIO 25** | `OUTPUT` | Active HIGH; 250 ms manual FIRE beep only |
| All Modules | GND | **GND** | Common Ground | Share a single common ground rail |

### HC-SR04 5 V to 3.3 V Voltage Divider (CRITICAL)

The HC-SR04 `VCC` is typically powered from **5 V** (`VIN` / `5V` pin), which makes its `ECHO` pin output **5 V**. ESP32 GPIOs are **3.3 V only** and are **not 5 V tolerant**. Connecting `ECHO` directly to `GPIO 18` can permanently damage the ESP32.

Wire a resistor voltage divider on `ECHO`:

```text
HC-SR04 ECHO (5V) ----[ R1 = 1 kOhm ]----+-----> ESP32 GPIO 18 (3.33V max)
                                          |
                                    [ R2 = 2 kOhm ]
                                          |
                                         GND
```

Output voltage calculation:

`V_out = 5.0V * (2000 / (1000 + 2000)) = 3.33V`

(Alternatively, `R1 = 10 kOhm` and `R2 = 20 kOhm` gives the same `3.33 V` ratio.)

---

## 4. Python & AI Pipeline Setup

### Step 1: Install Python Dependencies

```bash
pip install -r dashboard/requirements.txt
```

### Step 2: Generate Synthetic Dataset (>= 10,000 records)

```bash
python ai/generate_dataset.py
```

- Outputs `data/sensor_data.csv` (12,000 records by default, seed `42`).
- Covers `NORMAL`, `MOTION_EVENT`, `OBJECT_NEARBY`, and `MULTI_SENSOR_EVENT` across PIR warmup, IR debounced obstacles, ultrasonic valid/invalid/hysteresis ranges, and sensor noise.
- *Note: Labels are synthetically generated from explicit simulation rules and do not represent independently verified real-world events.*

### Step 3: Train the Decision Tree Model

```bash
python ai/train_model.py
```

- Uses `sklearn.tree.DecisionTreeClassifier(max_depth=6, min_samples_leaf=10, random_state=42)`.
- Performs stratified `70% / 15% / 15%` train/validation/test splits.
- Saves `ai/model/decision_tree.joblib`, `ai/model/training_config.json`, `ai/model/val_split.csv`, and `ai/model/test_split.csv`.

### Step 4: Evaluate the Model (Synthetic Test Split)

```bash
python ai/evaluate_model.py
```

- Computes Accuracy, Precision, Recall, F1-Score, and Confusion Matrix on the held-out synthetic test split.
- Saves `reports/evaluation_report.txt` and `reports/confusion_matrix.png`.
- *Note: Reported metrics measure performance on synthetic data only and do not establish real-world accuracy.*

### Step 5: Export Model to ESP32 C++ Header

```bash
python ai/export_model.py
```

- Generates `esp32/model/ai_model.h` with identical feature preprocessing (`compute_ai_features`) and readable C++ `if/else` decision tree rules (`predict_ai_tree`).

---

## 5. ESP32 Firmware Setup & Deployment

1. Ensure `esp32/model/ai_model.h` is present inside `esp32/model/` (generated by `python ai/export_model.py`).
2. Open `esp32/tactical_radar.ino` in **Arduino IDE** (with the **esp32** board package by Espressif installed).
   - No external third-party Arduino libraries are required (`WiFi.h` and `WebServer.h` are built into the ESP32 core).
3. Select your ESP32 board (e.g., **ESP32 Dev Module**) and the appropriate COM port.
4. Click **Upload**.
5. Open Serial Monitor at `115200` baud to verify:
   - `Wi-Fi AP 'TACTICAL_RADAR': STARTED`
   - `AP IP Address: 192.168.4.1`
   - `AI Model Available: YES (ai_model.h)`

---

## 6. Wi-Fi Connection & Launching Streamlit

1. On the laptop running Streamlit, connect to the ESP32 Wi-Fi Access Point:
   - **SSID:** `TACTICAL_RADAR`
   - **Password:** `12345678`
2. Launch the command-center dashboard:

```bash
streamlit run dashboard/app.py
```

3. The dashboard connects automatically to `http://192.168.4.1` and polls `/api/data` every **400 ms**.
   - You can customize the ESP32 base URL in the Streamlit sidebar if needed.

---

## 7. HTTP REST API Reference

### `GET /api/data`
Returns live sensor telemetry, on-device AI prediction, buzzer state, and uptime:

```json
{
  "pir": 1,
  "pir_raw": 1,
  "pir_ready": true,
  "pir_warmup_remaining_ms": 0,
  "ir": 0,
  "ir_raw": 0,
  "distance_raw": 14.25,
  "distance": 14.10,
  "ultrasonic_valid": true,
  "distance_detected": true,
  "fire_busy": false,
  "ai_class": "MULTI_SENSOR_EVENT",
  "ai_confidence": 1.0000,
  "ai_available": true,
  "ai_source": "esp32_decision_tree",
  "sensors_involved": "PIR + ULTRASONIC",
  "uptime_ms": 48210
}
```

### `GET /api/health`
Returns device status, firmware version, Wi-Fi AP info, and AI readiness:

```json
{
  "status": "online",
  "firmware_version": "1.0.0",
  "wifi_ap_status": "active",
  "ssid": "TACTICAL_RADAR",
  "ip": "192.168.4.1",
  "connected_clients": 1,
  "ai_available": true,
  "ai_source": "esp32_decision_tree",
  "uptime_ms": 48500
}
```

### `POST /api/fire`
Triggers a single non-blocking **250 ms** buzzer beep. Rejects overlapping clicks:
- **HTTP `200 OK`**: `{"status":"accepted","fire_busy":true,"duration_ms":250,"message":"Short buzzer notification triggered"}`
- **HTTP `409 Conflict`**: `{"status":"busy","fire_busy":true,"message":"Buzzer is currently active"}`

---

## 8. Troubleshooting

- **Dashboard shows `ESP32 OFFLINE`**:
  - Verify your laptop is connected to Wi-Fi SSID `TACTICAL_RADAR` (not your home/office Wi-Fi).
  - Test `http://192.168.4.1/api/health` in a browser or `curl`.
  - If Windows marks the AP as "No Internet" and disconnects automatically, disable "Connect automatically" on other nearby networks while testing.
- **PIR shows `WARMING UP` for 30 seconds**:
  - Expected behavior. HC-SR501 PIR modules stabilize during the first 30 seconds after boot; `pir` remains `0` until `pir_ready` becomes `true`.
- **IR sensor reads inverted (`1` when nothing is present)**:
  - Set `IR_ACTIVE_LOW = false;` in `esp32/tactical_radar.ino` and re-upload.
- **Ultrasonic shows `INVALID` or `OUT OF RADAR RANGE`**:
  - Check HC-SR04 5 V power, common ground, `TRIG` (GPIO 5), and voltage-divided `ECHO` (GPIO 18).
  - Distances `< 2 cm` or `> 400 cm` (or acoustic timeouts) are rejected as `INVALID` (`-1.0`).
  - Valid distances `> 20 cm` appear in Sensor Monitoring and Distance History, while the radar scope correctly displays `OUT OF RADAR RANGE`.
