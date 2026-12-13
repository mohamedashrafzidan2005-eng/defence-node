/**
 * ============================================================================
 * AI-Powered Embedded IoT Tactical Radar Monitoring System
 * ESP32 Embedded Firmware (Wi-Fi AP + HTTP JSON REST API + On-Device AI)
 * ============================================================================
 *
 * Hardware Connections:
 *   - PIR Motion Sensor    -> GPIO 27 (3.3V output, INPUT_PULLDOWN)
 *   - IR Obstacle Sensor   -> GPIO 26 (Active LOW configurable, INPUT_PULLUP)
 *   - HC-SR04 TRIG         -> GPIO 5  (OUTPUT)
 *   - HC-SR04 ECHO         -> GPIO 18 (INPUT via 5V -> 3.3V voltage divider!)
 *   - Active Buzzer        -> GPIO 25 (OUTPUT, active HIGH configurable)
 *
 * SAFETY WARNING:
 *   HC-SR04 ECHO outputs 5V. ALWAYS use a resistor voltage divider (e.g., 1k + 2k
 *   ohm) before connecting ECHO to GPIO 18. Never expose ESP32 GPIOs to 5V.
 *
 * Network Configuration:
 *   - Mode: Wi-Fi SoftAP (No internet/cloud/MQTT required)
 *   - SSID: TACTICAL_RADAR
 *   - PASS: 12345678
 *   - IP  : 192.168.4.1
 */

#include <WiFi.h>
#include <WebServer.h>
#include <math.h>
#include <stdio.h>

// Include exported scikit-learn Decision Tree model if present; otherwise keep
// a rule-based fallback so firmware still compiles and operates safely.
#if defined(__has_include)
  #if __has_include("model/ai_model.h")
    #include "model/ai_model.h"
    #define HAS_EXPORTED_AI_MODEL 1
  #else
    #define HAS_EXPORTED_AI_MODEL 0
  #endif
#else
  #include "model/ai_model.h"
  #define HAS_EXPORTED_AI_MODEL 1
#endif

// ----------------------------------------------------------------------------
// Network & Firmware Constants
// ----------------------------------------------------------------------------
constexpr const char* AP_SSID = "TACTICAL_RADAR";
constexpr const char* AP_PASS = "12345678";
constexpr const char* FIRMWARE_VERSION = "1.0.0";

const IPAddress AP_IP(192, 168, 4, 1);
const IPAddress AP_GATEWAY(192, 168, 4, 1);
const IPAddress AP_SUBNET(255, 255, 255, 0);

// ----------------------------------------------------------------------------
// GPIO Pin Configuration
// ----------------------------------------------------------------------------
constexpr int PIN_PIR = 27;
constexpr int PIN_IR = 26;
constexpr int PIN_TRIG = 5;
constexpr int PIN_ECHO = 18;
constexpr int PIN_BUZZER = 25;

// Configurable active polarity
constexpr bool IR_ACTIVE_LOW = true;
constexpr bool BUZZER_ACTIVE_HIGH = true;

// ----------------------------------------------------------------------------
// Timing & Sensor Processing Constants
// ----------------------------------------------------------------------------
constexpr unsigned long PIR_WARMUP_MS = 30000UL;          // 30-second PIR warmup
constexpr unsigned long SENSOR_SAMPLE_INTERVAL_MS = 60UL; // ~16 Hz ultrasonic ping cadence
constexpr unsigned long AI_PREV_SNAPSHOT_MS = 250UL;      // Delta window for velocity/motion AI feature
constexpr unsigned long BUZZER_BEEP_MS = 250UL;           // Single 250 ms FIRE notification beep

constexpr int IR_DEBOUNCE_SAMPLES = 3;                    // Consecutive samples required for IR state change

constexpr int ULTRASONIC_MEDIAN_WINDOW = 5;
constexpr int ULTRASONIC_MIN_VALID_SAMPLES = 3;
constexpr unsigned long ULTRASONIC_TIMEOUT_US = 30000UL;  // ~515 cm bounded echo timeout
constexpr float MIN_VALID_DISTANCE_CM = 2.0f;
constexpr float MAX_VALID_DISTANCE_CM = 400.0f;
constexpr float INVALID_DISTANCE_CM = -1.0f;

constexpr float PROXIMITY_ENTER_CM = 20.0f;               // Enter detection below 20 cm
constexpr float PROXIMITY_EXIT_CM = 22.0f;                // Leave detection above 22 cm

// ----------------------------------------------------------------------------
// Global State
// ----------------------------------------------------------------------------
WebServer server(80);

unsigned long bootTimeMs = 0;
unsigned long lastSensorSampleMs = 0;
unsigned long lastAiSnapshotMs = 0;

// PIR state
int pirRaw = 0;
int pirProcessed = 0;
bool pirReady = false;

// IR state + debounce
int irRaw = 0;
int irProcessed = 0;
int irCandidate = 0;
int irConsecutiveCount = 0;

// Ultrasonic state + 5-sample median buffer
float ultrasonicBuffer[ULTRASONIC_MEDIAN_WINDOW] = {
    INVALID_DISTANCE_CM,
    INVALID_DISTANCE_CM,
    INVALID_DISTANCE_CM,
    INVALID_DISTANCE_CM,
    INVALID_DISTANCE_CM
};
int ultrasonicBufIdx = 0;
float distanceRawCm = INVALID_DISTANCE_CM;
float distanceFilteredCm = INVALID_DISTANCE_CM;
float prevDistanceForAiCm = INVALID_DISTANCE_CM;
bool ultrasonicValid = false;
bool distanceDetected = false;

// Buzzer state (non-blocking FIRE notification)
bool fireBusy = false;
unsigned long fireStartMs = 0;

// AI inference output
const char* aiClass = "NORMAL";
float aiConfidence = 1.0f;
bool aiAvailable = false;
const char* aiSource = "fallback_rules";

// ----------------------------------------------------------------------------
// Fallback AI Rule Classifier (used only if model/ai_model.h is unavailable)
// Uses built-in parameter types so Arduino IDE's auto-prototyper never fails.
// ----------------------------------------------------------------------------
void predictFallbackRules(
    int pir,
    int ir,
    int ready,
    float distCm,
    float prevDistCm,
    bool detected,
    const char*& outClass,
    float& outConfidence
) {
    const int pirActive = (ready != 0 && pir != 0) ? 1 : 0;
    const int irActive = (ir != 0) ? 1 : 0;
    const bool valid = (distCm >= MIN_VALID_DISTANCE_CM && distCm <= MAX_VALID_DISTANCE_CM);
    const int proxActive = (valid && detected) ? 1 : 0;
    const int activeCount = pirActive + irActive + proxActive;

    const bool prevValid = (prevDistCm >= MIN_VALID_DISTANCE_CM && prevDistCm <= MAX_VALID_DISTANCE_CM);
    const bool rapidApproach = (valid && prevValid && fabsf(distCm - prevDistCm) >= 4.0f && distCm <= 80.0f);

    if (activeCount >= 2) {
        outClass = "MULTI_SENSOR_EVENT";
        outConfidence = 0.90f;
        return;
    }
    if (proxActive == 1 || irActive == 1) {
        outClass = "OBJECT_NEARBY";
        outConfidence = 0.88f;
        return;
    }
    if (pirActive == 1 || rapidApproach) {
        outClass = "MOTION_EVENT";
        outConfidence = 0.85f;
        return;
    }
    outClass = "NORMAL";
    outConfidence = 0.92f;
}

// ----------------------------------------------------------------------------
// Hardware Helpers
// ----------------------------------------------------------------------------
void setBuzzerOutput(bool active) {
    if (BUZZER_ACTIVE_HIGH) {
        digitalWrite(PIN_BUZZER, active ? HIGH : LOW);
    } else {
        digitalWrite(PIN_BUZZER, active ? LOW : HIGH);
    }
}

int readLogicalIr() {
    const int rawPin = digitalRead(PIN_IR);
    if (IR_ACTIVE_LOW) {
        return (rawPin == LOW) ? 1 : 0;
    }
    return (rawPin == HIGH) ? 1 : 0;
}

float measureSingleUltrasonicCm() {
    digitalWrite(PIN_TRIG, LOW);
    delayMicroseconds(2);
    digitalWrite(PIN_TRIG, HIGH);
    delayMicroseconds(10);
    digitalWrite(PIN_TRIG, LOW);

    const unsigned long durationUs = pulseIn(PIN_ECHO, HIGH, ULTRASONIC_TIMEOUT_US);
    if (durationUs == 0UL) {
        // Timeout or no echo: return INVALID sentinel, never 0.0 cm.
        return INVALID_DISTANCE_CM;
    }

    // Speed of sound ~0.0343 cm/us (round-trip divided by 2)
    const float cm = (static_cast<float>(durationUs) * 0.0343f) * 0.5f;
    if (cm < MIN_VALID_DISTANCE_CM || cm > MAX_VALID_DISTANCE_CM) {
        return INVALID_DISTANCE_CM;
    }
    return cm;
}

float computeMedianValid(const float samples[], int length, int minValidRequired) {
    float validValues[ULTRASONIC_MEDIAN_WINDOW];
    int count = 0;

    for (int i = 0; i < length; ++i) {
        if (samples[i] >= MIN_VALID_DISTANCE_CM && samples[i] <= MAX_VALID_DISTANCE_CM) {
            validValues[count++] = samples[i];
        }
    }

    if (count < minValidRequired) {
        return INVALID_DISTANCE_CM;
    }

    // Simple insertion sort on <= 5 floats
    for (int i = 1; i < count; ++i) {
        const float key = validValues[i];
        int j = i - 1;
        while (j >= 0 && validValues[j] > key) {
            validValues[j + 1] = validValues[j];
            --j;
        }
        validValues[j + 1] = key;
    }

    if ((count % 2) == 1) {
        return validValues[count / 2];
    }
    return 0.5f * (validValues[(count / 2) - 1] + validValues[count / 2]);
}

// ----------------------------------------------------------------------------
// Periodic Sensor Processing & Local AI Inference
// ----------------------------------------------------------------------------
void updateBuzzer(unsigned long nowMs) {
    if (fireBusy && (nowMs - fireStartMs >= BUZZER_BEEP_MS)) {
        setBuzzerOutput(false);
        fireBusy = false;
    }
}

void updateSensorsAndAi(unsigned long nowMs) {
    // 1. PIR sensor with 30-second warmup protection
    pirRaw = (digitalRead(PIN_PIR) == HIGH) ? 1 : 0;
    pirReady = (nowMs - bootTimeMs) >= PIR_WARMUP_MS;
    pirProcessed = pirReady ? pirRaw : 0;

    // 2. IR obstacle sensor with consecutive-sample debouncing
    irRaw = readLogicalIr();
    if (irRaw == irCandidate) {
        if (irConsecutiveCount < IR_DEBOUNCE_SAMPLES) {
            ++irConsecutiveCount;
        }
    } else {
        irCandidate = irRaw;
        irConsecutiveCount = 1;
    }
    if (irConsecutiveCount >= IR_DEBOUNCE_SAMPLES) {
        irProcessed = irCandidate;
    }

    // 3. Ultrasonic HC-SR04 with 5-sample median filter and invalid rejection
    distanceRawCm = measureSingleUltrasonicCm();
    ultrasonicBuffer[ultrasonicBufIdx] = distanceRawCm;
    ultrasonicBufIdx = (ultrasonicBufIdx + 1) % ULTRASONIC_MEDIAN_WINDOW;

    const float medianCm = computeMedianValid(
        ultrasonicBuffer,
        ULTRASONIC_MEDIAN_WINDOW,
        ULTRASONIC_MIN_VALID_SAMPLES
    );
    distanceFilteredCm = medianCm;
    ultrasonicValid = (distanceFilteredCm >= MIN_VALID_DISTANCE_CM &&
                       distanceFilteredCm <= MAX_VALID_DISTANCE_CM);

    // 4. Proximity hysteresis (< 20 cm enter, > 22 cm leave)
    if (!ultrasonicValid) {
        distanceDetected = false;
    } else if (!distanceDetected && distanceFilteredCm < PROXIMITY_ENTER_CM) {
        distanceDetected = true;
    } else if (distanceDetected && distanceFilteredCm > PROXIMITY_EXIT_CM) {
        distanceDetected = false;
    }

    // 5. Run local AI inference on ESP32
#if HAS_EXPORTED_AI_MODEL
    const AiPrediction pred = predict_ai_model(
        pirProcessed,
        irProcessed,
        pirReady ? 1 : 0,
        distanceFilteredCm,
        prevDistanceForAiCm,
        distanceDetected ? 1 : 0
    );
    aiClass = pred.class_name;
    aiConfidence = pred.confidence;
    aiAvailable = AI_MODEL_AVAILABLE && pred.from_model;
    aiSource = "esp32_decision_tree";
#else
    predictFallbackRules(
        pirProcessed,
        irProcessed,
        pirReady ? 1 : 0,
        distanceFilteredCm,
        prevDistanceForAiCm,
        distanceDetected,
        aiClass,
        aiConfidence
    );
    aiAvailable = false;
    aiSource = "fallback_rules";
#endif

    // Snapshot previous valid filtered distance every ~250 ms for motion delta feature
    if (nowMs - lastAiSnapshotMs >= AI_PREV_SNAPSHOT_MS) {
        lastAiSnapshotMs = nowMs;
        prevDistanceForAiCm = distanceFilteredCm;
    }
}

void formatSensorsInvolved(char* buf, size_t len) {
    const bool p = (pirReady && pirProcessed == 1);
    const bool i = (irProcessed == 1);
    const bool u = (ultrasonicValid && distanceDetected);

    if (!p && !i && !u) {
        snprintf(buf, len, "NONE");
        return;
    }

    buf[0] = '\0';
    auto appendTag = [&](const char* tag) {
        if (buf[0] != '\0') {
            strncat(buf, " + ", len - strlen(buf) - 1);
        }
        strncat(buf, tag, len - strlen(buf) - 1);
    };

    if (p) appendTag("PIR");
    if (i) appendTag("IR");
    if (u) appendTag("ULTRASONIC");
}

// ----------------------------------------------------------------------------
// HTTP REST API Handlers
// ----------------------------------------------------------------------------
void sendJsonResponse(int httpCode, const char* jsonBody) {
    server.sendHeader("Cache-Control", "no-store");
    server.sendHeader("Access-Control-Allow-Origin", "*");
    server.send(httpCode, "application/json", jsonBody);
}

void handleGetData() {
    const unsigned long nowMs = millis();
    const unsigned long uptimeMs = nowMs - bootTimeMs;
    const unsigned long warmupRemainingMs =
        pirReady ? 0UL : (PIR_WARMUP_MS - (nowMs - bootTimeMs));

    char sensorsInvolved[48];
    formatSensorsInvolved(sensorsInvolved, sizeof(sensorsInvolved));

    char payload[512];
    snprintf(
        payload,
        sizeof(payload),
        "{"
        "\"pir\":%d,"
        "\"pir_raw\":%d,"
        "\"pir_ready\":%s,"
        "\"pir_warmup_remaining_ms\":%lu,"
        "\"ir\":%d,"
        "\"ir_raw\":%d,"
        "\"distance_raw\":%.2f,"
        "\"distance\":%.2f,"
        "\"ultrasonic_valid\":%s,"
        "\"distance_detected\":%s,"
        "\"fire_busy\":%s,"
        "\"ai_class\":\"%s\","
        "\"ai_confidence\":%.4f,"
        "\"ai_available\":%s,"
        "\"ai_source\":\"%s\","
        "\"sensors_involved\":\"%s\","
        "\"uptime_ms\":%lu"
        "}",
        pirProcessed,
        pirRaw,
        pirReady ? "true" : "false",
        warmupRemainingMs,
        irProcessed,
        irRaw,
        distanceRawCm,
        distanceFilteredCm,
        ultrasonicValid ? "true" : "false",
        distanceDetected ? "true" : "false",
        fireBusy ? "true" : "false",
        aiClass,
        aiConfidence,
        aiAvailable ? "true" : "false",
        aiSource,
        sensorsInvolved,
        uptimeMs
    );

    sendJsonResponse(200, payload);
}

void handleGetHealth() {
    const unsigned long uptimeMs = millis() - bootTimeMs;
    const int clients = WiFi.softAPgetStationNum();
    const bool apActive = (WiFi.getMode() & WIFI_AP) != 0;

    char payload[320];
    snprintf(
        payload,
        sizeof(payload),
        "{"
        "\"status\":\"online\","
        "\"firmware_version\":\"%s\","
        "\"wifi_ap_status\":\"%s\","
        "\"ssid\":\"%s\","
        "\"ip\":\"%s\","
        "\"connected_clients\":%d,"
        "\"ai_available\":%s,"
        "\"ai_source\":\"%s\","
        "\"uptime_ms\":%lu"
        "}",
        FIRMWARE_VERSION,
        apActive ? "active" : "inactive",
        AP_SSID,
        WiFi.softAPIP().toString().c_str(),
        clients,
        aiAvailable ? "true" : "false",
        aiSource,
        uptimeMs
    );

    sendJsonResponse(200, payload);
}

void handlePostFire() {
    const unsigned long nowMs = millis();
    updateBuzzer(nowMs);

    if (fireBusy) {
        sendJsonResponse(
            409,
            "{\"status\":\"busy\",\"fire_busy\":true,\"message\":\"Buzzer is currently active\"}"
        );
        return;
    }

    fireBusy = true;
    fireStartMs = nowMs;
    setBuzzerOutput(true);

    char payload[192];
    snprintf(
        payload,
        sizeof(payload),
        "{\"status\":\"accepted\",\"fire_busy\":true,\"duration_ms\":%lu,\"message\":\"Short buzzer notification triggered\"}",
        BUZZER_BEEP_MS
    );
    sendJsonResponse(200, payload);
}

void handleNotFound() {
    if (server.uri() == "/api/fire" && server.method() != HTTP_POST) {
        sendJsonResponse(405, "{\"error\":\"method_not_allowed\",\"message\":\"Use POST /api/fire\"}");
        return;
    }
    sendJsonResponse(404, "{\"error\":\"not_found\",\"message\":\"Unknown API endpoint\"}");
}

// ----------------------------------------------------------------------------
// Arduino Setup & Main Loop
// ----------------------------------------------------------------------------
void setup() {
    Serial.begin(115200);
    bootTimeMs = millis();

    // Configure sensor & buzzer GPIOs
    pinMode(PIN_PIR, INPUT_PULLDOWN);
    pinMode(PIN_IR, INPUT_PULLUP);
    pinMode(PIN_TRIG, OUTPUT);
    pinMode(PIN_ECHO, INPUT);
    pinMode(PIN_BUZZER, OUTPUT);

    digitalWrite(PIN_TRIG, LOW);
    setBuzzerOutput(false);

    // Start standalone Wi-Fi Access Point (no router or cloud required)
    WiFi.mode(WIFI_AP);
    WiFi.softAPConfig(AP_IP, AP_GATEWAY, AP_SUBNET);
    const bool apOk = WiFi.softAP(AP_SSID, AP_PASS);

    Serial.println();
    Serial.println(F("=== TACTICAL RADAR ESP32 BOOT ==="));
    Serial.printf("Wi-Fi AP '%s': %s\n", AP_SSID, apOk ? "STARTED" : "FAILED");
    Serial.printf("AP IP Address: %s\n", WiFi.softAPIP().toString().c_str());
    Serial.printf("AI Model Available: %s\n", HAS_EXPORTED_AI_MODEL ? "YES (ai_model.h)" : "NO (fallback)");

    // Register HTTP REST API endpoints (Streamlit is the sole frontend)
    server.on("/api/data", HTTP_GET, handleGetData);
    server.on("/api/health", HTTP_GET, handleGetHealth);
    server.on("/api/fire", HTTP_POST, handlePostFire);
    server.onNotFound(handleNotFound);
    server.begin();

    Serial.println(F("HTTP REST API listening on port 80."));
}

void loop() {
    const unsigned long nowMs = millis();

    // Non-blocking buzzer timeout check
    updateBuzzer(nowMs);

    // Periodic sensor acquisition + on-device AI inference
    if (nowMs - lastSensorSampleMs >= SENSOR_SAMPLE_INTERVAL_MS) {
        lastSensorSampleMs = nowMs;
        updateSensorsAndAi(nowMs);
    }

    // Serve HTTP requests from Streamlit dashboard
    server.handleClient();
}
