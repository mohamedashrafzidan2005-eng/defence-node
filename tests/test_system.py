"""Automated software verification suite for the Tactical Radar System."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import py_compile
import re
import subprocess
import sys
import tempfile
import threading
import time

import joblib
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.features import CLASS_NAMES, FEATURE_NAMES, compute_features, feature_dict_to_vector


def _parse_and_eval_cpp_header(header_path: Path, raw_cases: list[tuple[int, int, int, float, float, int]]) -> list[tuple[int, str, float]]:
    """Parse esp32/model/ai_model.h directly and evaluate its C++ decision rules with float32/float64 semantics."""
    text = header_path.read_text(encoding="utf-8")

    # Verify key C++ constants exist
    assert "constexpr bool AI_MODEL_AVAILABLE = true;" in text
    assert f"constexpr int AI_NUM_FEATURES = {len(FEATURE_NAMES)};" in text
    assert f"constexpr int AI_NUM_CLASSES = {len(CLASS_NAMES)};" in text

    # Extract body of predict_ai_tree
    match = re.search(
        r"inline AiPrediction predict_ai_tree\(const float features\[AI_NUM_FEATURES\]\)\s*\{(.*?)\n\}",
        text,
        re.DOTALL,
    )
    assert match is not None, "Could not locate predict_ai_tree in ai_model.h"
    body_lines = [line.strip() for line in match.group(1).splitlines() if line.strip()]

    # Recursive descent parser for generated if/else/return blocks
    def parse_block(idx: int) -> tuple[dict, int]:
        line = body_lines[idx]
        if_match = re.match(
            r"if\s*\(static_cast<double>\(features\[(\d+)\]\)\s*<=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\)\s*\{",
            line,
        )
        if if_match:
            feat_idx = int(if_match.group(1))
            thresh = float(if_match.group(2))
            left_node, next_idx = parse_block(idx + 1)
            assert body_lines[next_idx] == "} else {", f"Expected '}} else {{' at line: {body_lines[next_idx]}"
            right_node, end_idx = parse_block(next_idx + 1)
            assert body_lines[end_idx] == "}", f"Expected '}}' at line: {body_lines[end_idx]}"
            return {"type": "node", "feat": feat_idx, "thresh": thresh, "left": left_node, "right": right_node}, end_idx + 1

        ret_match = re.match(
            r"return AiPrediction\{(\d+),\s*AI_CLASS_NAMES\[\d+\],\s*([0-9.]+)f,\s*true\};",
            line,
        )
        assert ret_match is not None, f"Unexpected statement in predict_ai_tree: {line}"
        cid = int(ret_match.group(1))
        conf = float(ret_match.group(2))
        return {"type": "leaf", "class_id": cid, "class_name": CLASS_NAMES[cid], "confidence": conf}, idx + 1

    root, consumed = parse_block(0)
    assert consumed == len(body_lines)

    def eval_cpp_features(pir: int, ir: int, pir_ready: int, dist: float, prev_dist: float, detected: int) -> list[np.float32]:
        # Mirrors compute_ai_features in esp32/model/ai_model.h using IEEE-754 float32
        pir_ready_v = 1 if pir_ready != 0 else 0
        pir_v = 1 if (pir_ready_v != 0 and pir != 0) else 0
        ir_v = 1 if ir != 0 else 0

        d32 = np.float32(dist)
        pd32 = np.float32(prev_dist)
        cur_valid = (not np.isnan(d32)) and (not np.isinf(d32)) and (np.float32(2.0) <= d32 <= np.float32(400.0))
        prev_valid = (not np.isnan(pd32)) and (not np.isinf(pd32)) and (np.float32(2.0) <= pd32 <= np.float32(400.0))

        norm_d = np.float32(round(float(d32) * 1000.0) / 1000.0) if cur_valid else np.float32(-1.0)
        norm_p = np.float32(round(float(pd32) * 1000.0) / 1000.0) if prev_valid else np.float32(-1.0)
        d_chg = np.float32(round(float(np.float32(norm_d - norm_p)) * 1000.0) / 1000.0) if (cur_valid and prev_valid) else np.float32(0.0)
        prox_v = 1 if (cur_valid and detected != 0) else 0
        rapid = cur_valid and prev_valid and (abs(float(d_chg)) >= 4.0) and (float(norm_d) <= 80.0)
        mot_v = 1 if (pir_v == 1 or rapid) else 0

        return [
            np.float32(pir_v),
            np.float32(ir_v),
            np.float32(pir_ready_v),
            norm_d,
            norm_p,
            d_chg,
            np.float32(1.0 if cur_valid else 0.0),
            np.float32(prox_v),
            np.float32(mot_v),
        ]

    def eval_tree(node: dict, feats: list[np.float32]) -> tuple[int, str, float]:
        while node["type"] == "node":
            if float(feats[node["feat"]]) <= node["thresh"]:
                node = node["left"]
            else:
                node = node["right"]
        return node["class_id"], node["class_name"], node["confidence"]

    return [eval_tree(root, eval_cpp_features(*case)) for case in raw_cases]


def test_python_syntax_all_files() -> None:
    py_files = [
        REPO_ROOT / "ai" / "features.py",
        REPO_ROOT / "ai" / "generate_dataset.py",
        REPO_ROOT / "ai" / "train_model.py",
        REPO_ROOT / "ai" / "evaluate_model.py",
        REPO_ROOT / "ai" / "export_model.py",
        REPO_ROOT / "dashboard" / "app.py",
    ]
    for path in py_files:
        assert path.exists(), f"Missing file: {path}"
        py_compile.compile(str(path), doraise=True)


def test_generated_artifacts_exist_and_valid() -> None:
    csv_path = REPO_ROOT / "data" / "sensor_data.csv"
    assert csv_path.exists()
    df = pd.read_csv(csv_path)
    assert len(df) >= 10000
    assert set(CLASS_NAMES).issubset(set(df["label"].unique()))
    assert (df["ultrasonic_valid"] == 0).any()
    assert (df.loc[df["ultrasonic_valid"] == 0, "distance_cm"] == -1.0).all()

    assert (REPO_ROOT / "ai" / "model" / "decision_tree.joblib").exists()
    assert (REPO_ROOT / "ai" / "model" / "training_config.json").exists()
    assert (REPO_ROOT / "reports" / "evaluation_report.txt").exists()
    assert (REPO_ROOT / "reports" / "confusion_matrix.png").exists()
    assert (REPO_ROOT / "esp32" / "model" / "ai_model.h").exists()


def test_python_and_cpp_prediction_consistency() -> None:
    """Verify 100% prediction parity between sklearn model and exported esp32/model/ai_model.h."""
    clf = joblib.load(REPO_ROOT / "ai" / "model" / "decision_tree.joblib")
    df_test = pd.read_csv(REPO_ROOT / "ai" / "model" / "test_split.csv")

    raw_cases: list[tuple[int, int, int, float, float, int]] = [
        (
            int(row.pir_raw),
            int(row.ir_raw),
            int(row.pir_ready),
            float(row.distance_cm),
            float(row.prev_distance_cm),
            int(row.distance_detected),
        )
        for row in df_test.itertuples(index=False)
    ]

    edge_cases = [
        (0, 0, 0, -1.0, -1.0, 0),    # Warmup + invalid ultrasonic
        (1, 0, 0, 15.0, 18.0, 1),    # PIR active during warmup -> ignored, ultrasonic near
        (1, 0, 1, 85.4, 86.0, 0),    # PIR motion out of radar range
        (0, 1, 1, -1.0, -1.0, 0),    # IR obstacle with invalid ultrasonic
        (0, 0, 1, 12.34, 12.50, 1),  # Ultrasonic proximity
        (1, 1, 1, 10.0, 15.0, 1),    # Multi-sensor all 3
        (0, 0, 1, 45.0, 62.0, 0),    # Rapid approach without PIR/IR
        (0, 0, 1, 400.0, 399.5, 0),  # Max valid range
    ]
    raw_cases.extend(edge_cases)

    feature_rows = [
        feature_dict_to_vector(compute_features(p, i, r, d, pd_val, det))
        for (p, i, r, d, pd_val, det) in raw_cases
    ]
    X_df = pd.DataFrame(feature_rows, columns=list(FEATURE_NAMES))
    py_preds = clf.predict(X_df)
    py_probs = clf.predict_proba(X_df)

    # 1. Always verify exact exported C++ AST rules from esp32/model/ai_model.h
    cpp_ast_preds = _parse_and_eval_cpp_header(REPO_ROOT / "esp32" / "model" / "ai_model.h", raw_cases)
    assert len(cpp_ast_preds) == len(raw_cases)

    for idx, (cpp_id, cpp_name, cpp_conf) in enumerate(cpp_ast_preds):
        py_id = int(py_preds[idx])
        py_conf = float(py_probs[idx][py_id])
        assert cpp_id == py_id, f"Class mismatch at {idx}: {cpp_id} != {py_id}"
        assert cpp_name == CLASS_NAMES[py_id]
        assert abs(cpp_conf - py_conf) <= 1e-4, f"Confidence mismatch at {idx}: {cpp_conf} != {py_conf}"

    # 2. If a working native g++ binary is executable in this environment, also compile & run natively
    cpp_harness = r"""
#include <iostream>
#include <iomanip>
#include "esp32/model/ai_model.h"

int main() {
    int pir, ir, pir_ready, detected;
    float dist, prev_dist;
    while (std::cin >> pir >> ir >> pir_ready >> dist >> prev_dist >> detected) {
        AiPrediction pred = predict_ai_model(pir, ir, pir_ready, dist, prev_dist, detected);
        std::cout << pred.class_id << " "
                  << pred.class_name << " "
                  << std::fixed << std::setprecision(6) << pred.confidence << "\n";
    }
    return 0;
}
"""
    try:
        probe = subprocess.run(["g++", "--version"], capture_output=True, text=True, check=False)
        can_run_gpp = probe.returncode == 0
    except OSError:
        can_run_gpp = False

    if can_run_gpp:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            src_path = tmp_path / "parity_test.cpp"
            exe_path = tmp_path / "parity_test.exe"
            src_path.write_text(cpp_harness, encoding="utf-8")
            compile_res = subprocess.run(
                ["g++", "-std=c++17", "-O2", f"-I{REPO_ROOT}", str(src_path), "-o", str(exe_path)],
                capture_output=True,
                text=True,
                check=True,
            )
            assert compile_res.returncode == 0
            stdin_lines = [
                f"{p} {i} {r} {d:.4f} {pd_val:.4f} {det}"
                for (p, i, r, d, pd_val, det) in raw_cases
            ]
            run_res = subprocess.run(
                [str(exe_path)],
                input="\n".join(stdin_lines) + "\n",
                capture_output=True,
                text=True,
                check=True,
            )
            native_lines = [ln.strip() for ln in run_res.stdout.strip().splitlines() if ln.strip()]
            assert len(native_lines) == len(raw_cases)
            for idx, line in enumerate(native_lines):
                cid_s, cname, cconf_s = line.split()
                py_id = int(py_preds[idx])
                assert int(cid_s) == py_id
                assert cname == CLASS_NAMES[py_id]
                assert abs(float(cconf_s) - float(py_probs[idx][py_id])) <= 1e-4


def test_firmware_requirements_present() -> None:
    ino_text = (REPO_ROOT / "esp32" / "tactical_radar.ino").read_text(encoding="utf-8")
    required_tokens = [
        'AP_SSID = "TACTICAL_RADAR"',
        'AP_PASS = "12345678"',
        "IPAddress AP_IP(192, 168, 4, 1)",
        "PIN_PIR = 27",
        "PIN_IR = 26",
        "PIN_TRIG = 5",
        "PIN_ECHO = 18",
        "PIN_BUZZER = 25",
        "PIR_WARMUP_MS = 30000UL",
        "BUZZER_BEEP_MS = 250UL",
        "PROXIMITY_ENTER_CM = 20.0f",
        "PROXIMITY_EXIT_CM = 22.0f",
        '"/api/data"',
        '"/api/health"',
        '"/api/fire"',
        "409",
        "model/ai_model.h",
    ]
    for token in required_tokens:
        assert token in ino_text, f"Missing firmware requirement token: {token}"


def test_dashboard_api_and_radar_constraints() -> None:
    """Verify API contract handling (200/409) and strict 0-20 cm radar rules."""
    import dashboard.app as app

    state = {"fire_until": 0.0}

    class MockEsp32Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/api/data":
                body = {
                    "pir": 1,
                    "pir_raw": 1,
                    "pir_ready": True,
                    "pir_warmup_remaining_ms": 0,
                    "ir": 0,
                    "ir_raw": 0,
                    "distance_raw": 12.4,
                    "distance": 12.1,
                    "ultrasonic_valid": True,
                    "distance_detected": True,
                    "fire_busy": time.monotonic() < state["fire_until"],
                    "ai_class": "MULTI_SENSOR_EVENT",
                    "ai_confidence": 0.99,
                    "ai_available": True,
                    "ai_source": "esp32_decision_tree",
                    "sensors_involved": "PIR + ULTRASONIC",
                    "uptime_ms": 42000,
                }
                raw = json.dumps(body).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(raw)
            elif self.path == "/api/health":
                body = {
                    "status": "online",
                    "firmware_version": "1.0.0",
                    "wifi_ap_status": "active",
                    "ssid": "TACTICAL_RADAR",
                    "ip": "192.168.4.1",
                    "connected_clients": 1,
                    "ai_available": True,
                    "uptime_ms": 42100,
                }
                raw = json.dumps(body).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(raw)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            if self.path == "/api/fire":
                now = time.monotonic()
                if now < state["fire_until"]:
                    self.send_response(409)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(
                        b'{"status":"busy","fire_busy":true,"message":"Buzzer is currently active"}'
                    )
                else:
                    state["fire_until"] = now + 0.25
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(
                        b'{"status":"accepted","fire_busy":true,"duration_ms":250}'
                    )
            else:
                self.send_response(404)
                self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), MockEsp32Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        base_url = f"http://127.0.0.1:{port}"
        data, err = app.fetch_esp32_data(base_url)
        assert err is None and data is not None
        required_keys = {
            "pir",
            "pir_raw",
            "pir_ready",
            "ir",
            "ir_raw",
            "distance_raw",
            "distance",
            "distance_detected",
            "fire_busy",
            "ai_class",
            "ai_confidence",
            "ai_available",
            "uptime_ms",
        }
        assert required_keys.issubset(set(data.keys()))

        health = app.fetch_esp32_health(base_url)
        assert health is not None and health["status"] == "online"

        msg1, lvl1 = app.trigger_fire_beep(base_url)
        assert "200" in msg1 and lvl1 == "green"
        msg2, lvl2 = app.trigger_fire_beep(base_url)
        assert "409" in msg2 and lvl2 == "amber"
        time.sleep(0.30)
        msg3, lvl3 = app.trigger_fire_beep(base_url)
        assert "200" in msg3 and lvl3 == "green"
    finally:
        server.shutdown()
        server.server_close()

    # Verify radar scale is ALWAYS 0-20 cm and never plots >20 cm or INVALID targets
    fig_in = app.build_radar_figure(
        latest={"distance": 12.1, "ultrasonic_valid": True, "pir_ready": True, "pir": 1, "ir": 0, "ai_class": "MULTI_SENSOR_EVENT"},
        history=[],
        connected=True,
    )
    assert list(fig_in.layout.polar.radialaxis.range) == [0, 20.0]
    assert list(fig_in.layout.polar.radialaxis.tickvals) == [5, 10, 15, 20]

    fig_out = app.build_radar_figure(
        latest={"distance": 85.5, "ultrasonic_valid": True, "pir_ready": True, "pir": 0, "ir": 0, "ai_class": "NORMAL"},
        history=[],
        connected=True,
    )
    assert "OUT OF RADAR RANGE" in fig_out.layout.title.text
    for trace in fig_out.data:
        assert all(r <= 20.0 for r in trace.r), "Target or trace exceeded 20 cm!"

    fig_invalid = app.build_radar_figure(
        latest={"distance": -1.0, "ultrasonic_valid": False, "pir_ready": True, "pir": 0, "ir": 0, "ai_class": "NORMAL"},
        history=[],
        connected=True,
    )
    assert "INVALID" in fig_invalid.layout.title.text
    trace_names = [t.name for t in fig_invalid.data if t.name]
    assert "Ultrasonic Target (0–20 cm)" not in trace_names


def test_streamlit_dashboard_renders_cleanly() -> None:
    """Verify dashboard/app.py renders without runtime exceptions in Streamlit AppTest."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(REPO_ROOT / "dashboard" / "app.py"))
    at.session_state["polling_enabled"] = False
    at.run(timeout=15)
    assert len(at.exception) == 0, f"Streamlit exceptions: {at.exception}"

