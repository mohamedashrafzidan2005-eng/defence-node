# TACTICAL RADAR
## An Embedded AI-Based Multi-Sensor Monitoring and Detection System

**Project Type:** Embedded Systems – Artificial Intelligence – IoT – Software Development  
**Main Controller:** ESP32  
**AI Model:** Decision Tree Classifier  
**Dashboard:** Python / Streamlit / Plotly  
**Communication:** Wi-Fi Access Point + HTTP + JSON

---

# 1. Project Overview

Tactical Radar is an embedded AI and IoT monitoring system designed to combine multiple sensors with an Edge AI model running directly on an ESP32 microcontroller.

The system collects readings from different sensors, processes the measurements, extracts meaningful features, and uses a Decision Tree model to classify sensor events.

The ESP32 performs the main embedded operations, including sensor acquisition, signal processing, AI inference, Wi-Fi communication, and buzzer control.

A separate Python-based Streamlit dashboard runs on a computer and receives the ESP32 data through HTTP requests. It provides a visual representation of the sensor readings, AI classifications, system status, and event history.

The dashboard uses a radar-inspired interface to visualize nearby ultrasonic measurements within a fixed display scale of 0–20 cm.

**Important:** The radar visualization is a user-interface representation. The sensors do not provide true 360-degree radar measurements or actual target bearing. The ultrasonic sensor measures distance in its sensing direction, while PIR and IR sensors provide motion or obstacle-related signals.

## 1.1 Main Objectives

- Build a multi-sensor embedded monitoring system.
- Combine different sensor technologies into one processing architecture.
- Apply signal filtering and sensor validation.
- Train a Machine Learning model using synthetic sensor data.
- Deploy the trained Decision Tree model on an ESP32.
- Perform AI inference locally using Edge AI.
- Establish communication between ESP32 and a Python dashboard.
- Visualize sensor measurements and AI classifications.
- Provide a manual buzzer notification function.
- Organize the system into independent hardware and software modules.

## 1.2 Main System Features

- Multi-sensor monitoring.
- ESP32-based embedded processing.
- Edge AI inference.
- Decision Tree classification.
- Wi-Fi Access Point communication.
- HTTP API and JSON data exchange.
- Streamlit monitoring dashboard.
- Radar-inspired visualization.
- Sensor event history.
- Manual buzzer notification.
- Online/offline system monitoring.

---

# 2. System Architecture

The system consists of five main engineering work packages:

1. Hardware Development.
2. ESP32 Embedded Firmware.
3. Machine Learning Development.
4. Model Conversion and Deployment.
5. Dashboard and Communication.

Each package has its own responsibilities and deliverables.

## 2.1 Overall Data Flow

The complete system follows this processing pipeline:

Sensors → ESP32 Data Acquisition → Signal Processing → Feature Extraction → AI Inference → HTTP/JSON Communication → Streamlit Dashboard.

The ESP32 is responsible for processing the real sensor inputs and running the deployed AI model. The computer is responsible for displaying the received information.

## 2.2 System Components

| Component | Responsibility |
|---|---|
| PIR Sensor | Motion-related detection |
| IR Sensor | Nearby obstacle detection |
| HC-SR04 | Ultrasonic distance measurement |
| ESP32 | Embedded processing and system control |
| Decision Tree | Sensor-pattern classification |
| Buzzer | Audible notification |
| Wi-Fi | Wireless communication |
| HTTP API | Data exchange |
| Streamlit | Dashboard interface |
| Plotly | Data visualization |

---

# 3. Hardware Development

The hardware section is responsible for the physical sensing layer and the electrical connections.

The prototype uses an ESP32 development board connected to three sensors and an active buzzer.

## 3.1 ESP32 Development Board

The ESP32 is the main microcontroller of the project.

It acts as the central processing unit and connects the physical hardware to the software system.

### Main Responsibilities

- Read digital sensor signals.
- Measure ultrasonic distance.
- Process sensor readings.
- Validate measurements.
- Extract AI input features.
- Run the Decision Tree inference code.
- Operate the buzzer.
- Create a Wi-Fi Access Point.
- Host the HTTP server.
- Send sensor and AI information as JSON.

The ESP32 is particularly useful because it provides integrated Wi-Fi connectivity and sufficient processing capabilities for a lightweight Decision Tree model.

## 3.2 PIR Sensor – Passive Infrared Sensor

**Purpose:** Motion-related detection.

The PIR sensor detects changes in infrared radiation within its field of view.

Human bodies and other warm objects emit infrared energy. When the distribution of infrared energy changes within the sensor's detection area, the PIR module can produce a digital output indicating motion.

### Working Principle

1. The sensor monitors infrared energy in its field of view.
2. It detects changes in the infrared pattern.
3. Its internal electronics process the signal.
4. The output pin changes state when motion is detected.

### Output

The PIR module provides a digital signal:

- HIGH: Motion detected.
- LOW: No motion detected.

The exact output behavior should be confirmed with the specific module configuration.

### Role in Tactical Radar

The PIR sensor provides a motion-related input to the ESP32.

Its signal is used by the embedded processing pipeline and contributes to the AI feature vector.

### PIR Warm-Up

PIR sensors may require an initial stabilization period after power-up.

The project uses a 30-second warm-up/readiness period in its defined processing design.

During this period, the PIR signal should not be treated as a fully reliable motion observation.

The `pir_ready` feature indicates whether the sensor has completed its initialization period.

### Limitations

- It does not measure distance.
- It does not provide an exact object position.
- It does not identify the detected person or object.
- It detects changes in infrared radiation rather than providing an image.

---

## 3.3 IR Obstacle Detection Sensor

**Purpose:** Nearby obstacle detection.

The IR obstacle sensor uses infrared light to detect the presence of an object in front of the sensor.

### Working Principle

The module generally contains:

- An infrared transmitter.
- An infrared receiver.
- Signal-processing electronics.
- A digital output.

The transmitter emits infrared light. When an object is present, some of the emitted light may reflect toward the receiver.

The module processes the received infrared signal and changes its digital output according to its detection threshold.

### Output

For the sensor configuration assumed in this project:

- LOW: Obstacle detected.
- HIGH: No obstacle detected.

This active-LOW behavior must be checked against the actual module.

### Role in Tactical Radar

The IR sensor provides an additional obstacle-related observation.

It complements the PIR and ultrasonic measurements.

For example:

- PIR detects motion-related activity.
- IR indicates an obstacle in its detection region.
- Ultrasonic provides a distance measurement.

Combining these signals provides more information than relying on a single sensor.

### Limitations

- It does not provide an accurate distance measurement.
- Its detection range depends on the module and object surface.
- Detection can be affected by lighting and environmental conditions.
- It does not identify the object's shape or identity.

---

## 3.4 HC-SR04 Ultrasonic Sensor

**Purpose:** Distance measurement.

The HC-SR04 measures distance using ultrasonic sound waves.

It is the primary distance-measurement sensor in this project.

### Main Pins

| Pin | Function |
|---|---|
| VCC | Power supply |
| TRIG | Trigger input |
| ECHO | Echo output |
| GND | Ground |

### Working Principle

The ultrasonic sensor measures the time required for an ultrasonic pulse to travel to an object and return.

The measurement process:

1. ESP32 sends a trigger pulse to the TRIG pin.
2. The sensor transmits an ultrasonic burst.
3. The sound wave travels toward an object.
4. The sound wave reflects from the object.
5. The sensor produces an ECHO pulse.
6. ESP32 measures the ECHO pulse duration.
7. The firmware calculates the distance.

The distance equation is:

Distance = (Time × Speed of Sound) / 2

The division by two is necessary because the sound travels to the object and then returns to the sensor.

### Role in Tactical Radar

The HC-SR04 provides the distance measurement used by the system.

The measured distance is used for:

- Proximity detection.
- AI feature extraction.
- Sensor visualization.
- Distance history.
- Radar-inspired display positioning.

### Distance Validation

The AI feature-processing code uses the following validity limits:

- Minimum valid distance: 2 cm.
- Maximum valid distance: 400 cm.

Values outside these limits, as well as invalid or non-finite values, are rejected.

The system should distinguish between:

- Valid measurement.
- Invalid measurement.
- Measurement timeout.
- Object outside the visualization range.

### Distance Filtering

The defined sensor-processing design uses a median filter based on five samples.

Median filtering helps reduce the influence of occasional noisy measurements.

Invalid readings should not be included as valid distance measurements.

### Proximity Detection

The system uses hysteresis to make proximity detection more stable:

- Enter proximity when distance falls below 20 cm.
- Exit proximity when distance rises above 22 cm.

Using separate entry and exit thresholds helps prevent rapid switching when the measured distance fluctuates around the threshold.

### Radar Display Range

The dashboard uses a fixed display scale:

- Center: 0 cm.
- First ring: 5 cm.
- Second ring: 10 cm.
- Third ring: 15 cm.
- Outer ring: 20 cm.

This is a visualization limit, not the physical measurement limit of the HC-SR04.

A valid measurement greater than 20 cm should be shown as `OUT OF RADAR RANGE`, not falsely represented as a 20 cm measurement.

Invalid measurements should be shown as `INVALID`, not as zero.

### Electrical Safety

The HC-SR04 ECHO output may operate at 5V, while ESP32 GPIO pins use 3.3V logic.

A voltage divider is therefore required between ECHO and the ESP32 input.

Example:

- R1 = 1 kΩ.
- R2 = 2 kΩ.

Connect R1 between ECHO and the GPIO node, and R2 between the GPIO node and GND.

The resulting voltage is approximately 3.33V when the ECHO signal is 5V.

The ESP32 and sensor must share a common ground.

---

## 3.5 Active Buzzer

**Purpose:** Audible notification.

The active buzzer is used to provide an audible notification when manually requested.

An active buzzer contains an internal oscillation circuit and can produce sound when supplied with the required electrical signal.

### Role in Tactical Radar

- Provide an audible notification.
- Allow manual testing from the dashboard.
- Indicate that a notification request has been accepted.

### FIRE Button Behavior

The dashboard provides a manual FIRE button.

In this project, FIRE is a software label for a manual buzzer notification/test function. It does not activate a weapon or external physical defense mechanism.

The intended behavior is:

1. Dashboard sends a POST request.
2. ESP32 checks whether the buzzer is already active.
3. If available, the request is accepted.
4. ESP32 activates the buzzer for approximately 250 ms.
5. The buzzer turns off automatically.
6. Another request is rejected while the buzzer is busy.

The firmware design uses non-blocking timing with `millis()` rather than holding the processor in a long delay.

---

# 4. Hardware Pin Mapping

The current project pin configuration is:

| Component | ESP32 GPIO |
|---|---:|
| PIR OUT | GPIO 27 |
| IR OUT | GPIO 26 |
| HC-SR04 TRIG | GPIO 5 |
| HC-SR04 ECHO | GPIO 18 |
| Active Buzzer | GPIO 25 |

The HC-SR04 ECHO connection must include the voltage divider.

All components must share a common ground.

The pin mapping should be checked against the final firmware before uploading.

---

# 5. ESP32 Embedded Firmware

The ESP32 firmware is the central software component.

It manages the hardware, performs sensor processing, runs the AI model, and provides the communication interface.

## 5.1 Sensor Data Acquisition

The firmware periodically reads the connected sensors.

It collects:

- PIR digital state.
- PIR readiness state.
- IR digital state.
- Ultrasonic raw measurement.
- Ultrasonic filtered measurement.
- Ultrasonic validity state.
- Proximity state.

The firmware must distinguish between raw readings and processed readings.

This separation makes it possible to inspect sensor behavior and diagnose measurement problems.

## 5.2 Sensor Processing

The processing stage is responsible for improving measurement reliability.

Its intended operations include:

- PIR warm-up handling.
- IR signal debouncing.
- Ultrasonic timeout handling.
- Invalid distance rejection.
- Median filtering.
- Proximity hysteresis.
- Previous-distance tracking.

## 5.3 Feature Extraction

Before running the AI model, sensor information is converted into a feature vector.

The current `ai_model.h` defines nine features:

| Index | Feature | Description |
|---:|---|---|
| 0 | `pir` | Processed PIR state |
| 1 | `ir` | Processed IR state |
| 2 | `pir_ready` | PIR initialization status |
| 3 | `distance_cm` | Current valid distance |
| 4 | `prev_distance_cm` | Previous valid distance |
| 5 | `distance_change_cm` | Difference between current and previous distance |
| 6 | `ultrasonic_valid` | Ultrasonic measurement validity |
| 7 | `distance_detected` | Proximity/distance detection state |
| 8 | `motion_indicator` | Combined motion indicator |

### Distance Change

The distance change is calculated as:

Distance Change = Current Distance - Previous Distance

This feature provides information about changes in the measured distance.

### Motion Indicator

The current AI header defines a motion indicator based on:

- Processed PIR detection.
- Absolute distance change of at least 4 cm.
- Current valid distance no greater than 80 cm for the rapid-change condition.

The current implementation uses the absolute distance difference, so it can detect both increasing and decreasing distance.

It should not be interpreted as a confirmed approach-direction measurement.

## 5.4 AI Inference

After feature extraction, the ESP32 sends the feature vector to the Decision Tree prediction function.

The current AI header provides:

- `compute_ai_features()`
- `predict_ai_tree()`
- `predict_ai_model()`
- `ai_is_valid_distance()`

The prediction result uses an `AiPrediction` structure containing:

- `class_id`
- `class_name`
- `confidence`
- `from_model`

The header identifies the model as:

- Model type: Decision Tree Classifier.
- Tree depth: 6.
- Number of leaves: 22.
- Number of features: 9.
- Number of classes: 4.
- Model version: `dt-synthetic-v1`.

The header marks the model as available using `AI_MODEL_AVAILABLE`.

The firmware must include the header and call the prediction function to perform actual inference.

---

# 6. Machine Learning Development

The Machine Learning work package is responsible for generating training data, preparing features, training the classifier, and evaluating its performance.

## 6.1 Dataset Generation

The project uses synthetic sensor data.

Synthetic data is generated programmatically to represent different combinations of sensor states and distance measurements.

The documented dataset-generation configuration uses:

- 12,000 records as the default dataset size.
- Random seed: 42.

The dataset is designed to include different sensor patterns, including normal states, motion events, nearby objects, and combined sensor events.

Synthetic data allows the model-development process to begin without requiring a manually collected and labeled physical dataset.

However, synthetic data does not replace real-world sensor testing.

## 6.2 Feature Engineering

The ML pipeline uses the same nine-feature contract as the embedded model.

The feature-processing pipeline must remain consistent between Python and C++.

Features include:

1. PIR state.
2. IR state.
3. PIR readiness.
4. Current distance.
5. Previous distance.
6. Distance change.
7. Ultrasonic validity.
8. Distance detection state.
9. Motion indicator.

## 6.3 Classification Categories

The project uses four classification categories.

### NORMAL

Represents a sensor pattern classified as normal under the synthetic training rules.

### MOTION_EVENT

Represents a pattern associated with motion-related activity.

### OBJECT_NEARBY

Represents a pattern associated with an object detected in the nearby distance/proximity region.

### MULTI_SENSOR_EVENT

Represents a combined sensor pattern in which multiple sensor observations contribute to the classification.

These are sensor-pattern categories, not verified identities or real-world threat classifications.

## 6.4 Model Training

The documented model configuration is:

- Algorithm: `DecisionTreeClassifier`.
- Maximum depth: 6.
- Minimum samples per leaf: 10.
- Random state: 42.

The documented dataset split is:

- 70% training.
- 15% validation.
- 15% testing.

Stratified splitting is used to preserve class proportions across the different datasets.

## 6.5 Model Evaluation

The evaluation stage measures model performance using:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Confusion matrix.

The results should be generated using the held-out synthetic test set.

**Important limitation:** Performance metrics calculated on synthetic data describe performance on that synthetic data distribution. They do not establish real-world detection accuracy or prove that the model will generalize to physical environments.

Real sensor recordings and physical validation are necessary before making real-world performance claims.

---

# 7. Model Conversion and Edge AI Deployment

This work package connects the Python Machine Learning environment to the embedded ESP32 environment.

A model trained using Python cannot automatically run as a Python object on a standard Arduino ESP32 firmware.

It must be converted into a format supported by the microcontroller.

## 7.1 Why Model Conversion Is Required

The training environment uses Python and Scikit-learn.

The embedded environment uses C++ and the Arduino framework.

Therefore, the trained Decision Tree must be represented using C++ code.

## 7.2 Decision Tree Conversion

A Decision Tree consists of:

- Decision nodes.
- Feature comparisons.
- Branches.
- Leaf nodes.
- Predicted classes.

The conversion process extracts the tree structure and generates equivalent C++ conditional statements.

For example, a conceptual decision node:

```python
if motion_indicator <= threshold:
    # Left branch
else:
    # Right branch
```

Can be represented in C++ as:

```cpp
if (motion_indicator <= threshold) {
    // Left branch
} else {
    // Right branch
}
```

This allows the ESP32 to perform prediction without loading the original Python model.

## 7.3 Generated C++ Header

The generated header is:

`esp32/model/ai_model.h`

The current header supplied for review contains:

- Model metadata.
- Feature definitions.
- Distance validation.
- Feature extraction.
- Decision Tree branches.
- Class labels.
- Prediction structure.
- Confidence values.

The header reports a depth-6 Decision Tree with 22 leaves and four output classes.

## 7.4 Python/C++ Prediction Parity

An important deployment test is prediction parity.

The same input feature vector should be processed by:

1. The Python model.
2. The generated C++ model.

The predicted class should match for the tested inputs.

Differences can occur if:

- Feature ordering changes.
- Threshold comparisons differ.
- Distance rounding differs.
- Invalid values are handled differently.
- Missing values are represented differently.
- Preprocessing differs between implementations.

A parity test should compare the two implementations using the same test records.

## 7.5 Edge AI Advantages

Running the model directly on the ESP32 provides several benefits:

- Local inference.
- Reduced dependence on a computer.
- No need to send raw sensor data to a remote AI service.
- Lower communication requirements for prediction.
- Faster local classification than a network-dependent inference pipeline.

The ESP32 remains responsible for sensor processing and model execution.

---

# 8. Dashboard and Communication

The dashboard and communication work package connects the embedded system to the computer interface.

## 8.1 Communication Architecture

The ESP32 creates a Wi-Fi Access Point.

The documented network configuration is:

| Setting | Value |
|---|---|
| Wi-Fi SSID | `TACTICAL_RADAR` |
| Password | `12345678` |
| ESP32 IP | `192.168.4.1` |

The computer connects to this network.

The Streamlit application sends HTTP requests to the ESP32 and receives JSON responses.

The system does not require MQTT or a cloud service in the described architecture.

## 8.2 HTTP API

The documented API contains three main endpoints.

### GET `/api/data`

Returns the latest sensor and AI information.

The intended response includes:

- PIR state.
- PIR readiness.
- IR state.
- Raw distance.
- Filtered distance.
- Ultrasonic validity.
- Proximity state.
- Buzzer busy state.
- AI class.
- AI confidence.
- AI availability.
- Prediction source.
- System uptime.

### GET `/api/health`

Returns system status information, including:

- ESP32 online status.
- Firmware version.
- Access Point status.
- AI availability.

### POST `/api/fire`

Requests a manual buzzer notification.

Expected behavior:

- HTTP 200: Request accepted.
- HTTP 409: Buzzer is busy.

The dashboard should handle both responses.

## 8.3 JSON Communication

JSON is used to exchange structured information.

A conceptual example of the response format is:

```json
{
  "pir": true,
  "pir_ready": true,
  "ir": false,
  "distance_raw_cm": 18.5,
  "distance_filtered_cm": 19.0,
  "ultrasonic_valid": true,
  "proximity": true,
  "fire_busy": false,
  "ai_class": "OBJECT_NEARBY",
  "ai_confidence": 0.91,
  "ai_available": true,
  "uptime_ms": 125000
}
```

This is an illustrative response structure. The final JSON keys and value types must match the actual ESP32 firmware implementation.

---

# 9. Streamlit Dashboard

The dashboard is developed using Python and Streamlit.

It provides a user interface for monitoring the system without hosting the frontend directly on the ESP32.

## 9.1 Dashboard Technologies

| Technology | Purpose |
|---|---|
| Python | Main dashboard programming language |
| Streamlit | Dashboard framework |
| Requests | HTTP communication |
| Pandas | Data handling |
| Plotly | Interactive visualizations |

## 9.2 Dashboard Components

### System Status

Displays whether the ESP32 is online or offline.

The dashboard should not fabricate sensor readings when communication is unavailable.

### Radar Visualization

The dashboard provides a radar-inspired circular interface.

The visualization includes:

- Circular grid.
- Distance rings.
- Sensor event markers.
- Radar sweep effect.
- Fading visual trail.
- Target/event display.

The visualization range is fixed to 0–20 cm.

The radar display is not a real rotating radar measurement and does not calculate true target bearing.

### Sensor Monitoring

Displays the latest readings from:

- PIR.
- IR.
- Ultrasonic.

### AI Monitoring

Displays:

- Predicted class.
- Confidence.
- AI availability.
- Prediction source.

### Event History

Stores and displays recent sensor and classification events received by the dashboard.

### Manual Notification

Provides a button that sends a request to the ESP32 to activate the buzzer for a short notification.

## 9.3 Dashboard Polling

The documented design uses a polling interval of approximately 400 ms.

The dashboard periodically requests updated data from:

`http://192.168.4.1/api/data`

The base URL should be configurable in the dashboard settings.

---

# 10. Software Architecture and Project Structure

The recommended repository organization is:

```text
Tactical_Radar/
│
├── hardware/
│   ├── circuit_diagram/
│   ├── pin_mapping.md
│   └── hardware_tests/
│
├── esp32/
│   ├── tactical_radar.ino
│   ├── sensors/
│   ├── communication/
│   └── model/
│       └── ai_model.h
│
├── ml/
│   ├── dataset/
│   ├── generate_dataset.py
│   ├── features.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   └── models/
│       └── model.pkl
│
├── model_deployment/
│   ├── export_model.py
│   ├── parity_test.py
│   └── reports/
│
├── dashboard/
│   ├── app.py
│   ├── components/
│   ├── communication.py
│   └── requirements.txt
│
├── tests/
│   ├── test_sensors.py
│   ├── test_api.py
│   └── test_integration.py
│
├── docs/
│   ├── architecture.md
│   ├── api_documentation.md
│   └── final_report.md
│
└── README.md
```

---

# 11. Team Responsibilities

The project is divided into five work packages.

## Team 1 – Hardware Development

**Main responsibility:** Physical hardware and electrical integration.

Tasks:

- Connect the ESP32.
- Connect PIR, IR, and ultrasonic sensors.
- Connect the active buzzer.
- Prepare the circuit diagram.
- Verify GPIO connections.
- Implement the ultrasonic voltage divider.
- Test individual sensors.
- Document electrical requirements.

Deliverables:

- Circuit diagram.
- Pin mapping.
- Hardware test report.
- Working prototype.

## Team 2 – ESP32 Firmware Development

**Main responsibility:** Embedded software and hardware control.

Tasks:

- Sensor acquisition.
- Sensor filtering.
- Measurement validation.
- Distance calculation.
- Proximity detection.
- Feature preparation.
- AI inference integration.
- Buzzer control.
- Wi-Fi Access Point.
- HTTP server.
- JSON response generation.

Deliverables:

- `tactical_radar.ino`
- Sensor drivers.
- Communication module.
- Firmware documentation.

## Team 3 – Machine Learning Development

**Main responsibility:** Dataset generation and model training.

Tasks:

- Generate synthetic data.
- Prepare features.
- Define classification categories.
- Train Decision Tree.
- Evaluate the model.
- Generate confusion matrix.
- Save the trained model.

Deliverables:

- Dataset.
- Training scripts.
- Evaluation scripts.
- Trained model.
- Evaluation report.

## Team 4 – Model Conversion and Deployment

**Main responsibility:** Convert the trained model into embedded C++.

Tasks:

- Extract the Decision Tree structure.
- Generate C++ conditional branches.
- Export model metadata.
- Generate `ai_model.h`.
- Match Python and C++ preprocessing.
- Perform prediction parity testing.
- Check embedded memory and execution requirements.

Deliverables:

- Export script.
- Generated C++ header.
- Parity test.
- Deployment report.

## Team 5 – Dashboard and Communication

**Main responsibility:** ESP32 communication and user interface.

Tasks:

- Implement HTTP requests.
- Handle JSON responses.
- Monitor ESP32 connectivity.
- Develop the Streamlit dashboard.
- Create radar visualization.
- Display sensor readings.
- Display AI predictions.
- Implement event history.
- Add manual buzzer notification.

Deliverables:

- Dashboard application.
- Communication module.
- API documentation.
- Dashboard documentation.

---

# 12. Integration Workflow

The five teams work independently but follow a shared integration process.

1. Hardware team provides the circuit and GPIO mapping.
2. Firmware team implements sensor acquisition and processing.
3. ML team provides the trained Decision Tree and feature contract.
4. Model deployment team converts the model into C++.
5. Firmware team integrates the generated header.
6. Communication team defines and implements the HTTP/JSON interface.
7. Dashboard team consumes the API and displays the information.
8. Integration testing verifies the complete system.

## 12.1 Important Integration Contracts

The teams must agree on:

- GPIO pin mapping.
- Sensor active HIGH/LOW behavior.
- Feature names and ordering.
- Distance units.
- Invalid measurement representation.
- AI class names.
- Confidence representation.
- HTTP endpoint names.
- JSON key names and data types.
- Buzzer behavior.
- Error handling.

These shared definitions prevent integration problems between independently developed modules.

---

# 13. Installation and Execution

## 13.1 ESP32 Setup

1. Install Arduino IDE.
2. Install the Espressif ESP32 board package.
3. Connect the ESP32 through USB.
4. Open `tactical_radar.ino`.
5. Ensure `ai_model.h` is available in the project.
6. Select the correct ESP32 board and serial port.
7. Compile the firmware.
8. Upload it to the ESP32.
9. Open Serial Monitor to inspect startup information.

The Arduino sketch must include the AI header and call the prediction function for Edge AI inference to operate.

## 13.2 Machine Learning Setup

Install Python dependencies required by the ML pipeline.

Example:

```bash
pip install numpy pandas scikit-learn matplotlib joblib
```

Generate the synthetic dataset:

```bash
python ml/generate_dataset.py
```

Train the model:

```bash
python ml/train_model.py
```

Evaluate the model:

```bash
python ml/evaluate_model.py
```

Export the model:

```bash
python model_deployment/export_model.py
```

The generated C++ header must be placed in the ESP32 firmware project.

## 13.3 Dashboard Setup

Install dashboard dependencies:

```bash
cd dashboard
pip install -r requirements.txt
```

Run Streamlit:

```bash
streamlit run app.py
```

Connect the computer to the ESP32 Wi-Fi Access Point and configure the dashboard to use:

```text
http://192.168.4.1
```

---

# 14. Testing and Validation

Testing should be performed at different system levels.

## 14.1 Hardware Testing

- Verify ESP32 power and startup.
- Test PIR output.
- Test IR output.
- Test ultrasonic distance measurements.
- Verify the ECHO voltage divider.
- Test buzzer activation.

## 14.2 Firmware Testing

- Verify sensor readings.
- Verify PIR warm-up.
- Verify IR debounce.
- Verify invalid distance handling.
- Verify median filtering.
- Verify proximity hysteresis.
- Verify non-blocking buzzer behavior.

## 14.3 Machine Learning Testing

- Verify dataset generation.
- Verify feature consistency.
- Evaluate the Decision Tree.
- Generate confusion matrix.
- Evaluate performance on held-out synthetic records.

## 14.4 Model Deployment Testing

- Verify generated C++ header.
- Compare Python and C++ predictions.
- Test invalid distances.
- Test class output.
- Check model availability.
- Measure memory usage and execution time.

## 14.5 Communication Testing

- Test Wi-Fi Access Point.
- Test `/api/data`.
- Test `/api/health`.
- Test `/api/fire`.
- Test JSON validity.
- Test timeout and disconnection handling.

## 14.6 Full Integration Testing

Test the complete pipeline:

Physical Sensor → ESP32 → Feature Extraction → AI Model → HTTP API → Dashboard.

The final integration test should verify that real sensor changes are reflected in the dashboard and that the displayed AI classification comes from the ESP32 inference result.

---

# 15. Current Implementation Status and Limitations

The project documentation and reviewed AI header establish the intended architecture and some specific implementation details.

The reviewed `ai_model.h` contains a generated Decision Tree implementation with nine features, four classes, depth six, and 22 leaves.

The project README describes a synthetic-data training pipeline, an ESP32 HTTP API, and a Streamlit dashboard.

However, the existence of the AI header and README alone does not prove that every module has been integrated, compiled, uploaded, or physically tested.

The following items should be verified against the complete source code and hardware:

- ESP32 sketch actually calls `predict_ai_model()`.
- The ESP32 sends the actual AI prediction in its JSON response.
- Python and C++ preprocessing produce matching features.
- The actual HTTP API matches the documented schema.
- Dashboard connection and polling work correctly.
- All sensors operate correctly with the selected modules.
- Physical measurements have been tested under real conditions.

## Important Technical Limitations

1. The Decision Tree is trained using synthetic sensor data.
2. Synthetic evaluation metrics are not real-world performance guarantees.
3. PIR and IR do not provide exact target coordinates.
4. HC-SR04 measures distance in its sensing direction, not full radar coverage.
5. The 0–20 cm radar interface is a visualization scale, not the sensor's physical measurement range.
6. AI classifications represent simulated sensor patterns and should not be interpreted as verified threat detection.
7. Real-world testing and calibration are required for stronger performance claims.

---

# 16. Future Improvements

Possible future improvements include:

- Collecting real sensor datasets.
- Testing the model under different environmental conditions.
- Comparing Decision Tree with other lightweight ML algorithms.
- Improving sensor fusion.
- Adding more robust sensor fault detection.
- Optimizing memory consumption.
- Adding model version management.
- Adding firmware update functionality.
- Improving dashboard event analytics.
- Performing extensive embedded and integration testing.

---

# 17. Conclusion

Tactical Radar combines embedded systems, multi-sensor acquisition, Machine Learning, Edge AI deployment, wireless communication, and interactive visualization in one integrated project.

The ESP32 serves as the central embedded platform, collecting sensor data, processing measurements, and executing the deployed Decision Tree model locally.

The Machine Learning pipeline generates synthetic training data and trains the classification model, while the model deployment component converts the trained tree into C++ code suitable for the ESP32.

Finally, the Wi-Fi and HTTP communication layer connects the embedded device to a Streamlit dashboard, providing a visual interface for monitoring sensor readings, AI predictions, and system events.

The project demonstrates an end-to-end engineering workflow from physical sensing and embedded programming to AI model deployment and IoT visualization.

**Project Identity: Embedded AI + IoT + Multi-Sensor Data Processing + Edge Deployment.**
