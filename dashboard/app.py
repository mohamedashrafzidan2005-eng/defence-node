"""
AI-Powered Embedded IoT Tactical Radar Monitoring System — Streamlit Command Center
===================================================================================
Direct HTTP JSON communication with ESP32 SoftAP (default: http://192.168.4.1).

Radar visualization rules enforced:
- Fixed 0–20 cm polar range with concentric rings at 5, 10, 15, and 20 cm.
- Never plots a target beyond the 20 cm outer ring.
- Readings > 20 cm are labeled OUT OF RADAR RANGE while preserving exact distance
  in the Sensor Monitoring and Distance History panels.
- Invalid readings (< 0 / sensor timeout) are marked INVALID, never 0 cm.
- Sweep animation is purely visual and never fabricates sensor detections.
- Hardware has no angular bearing sensor; PIR/IR/Ultrasonic indicators use
  clearly labeled illustrative sensor sectors rather than claiming 360° bearing.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta
import math
import time
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------
DEFAULT_ESP32_URL = "http://192.168.4.1"
RADAR_MAX_CM = 20.0
RADAR_RINGS_CM = [5, 10, 15, 20]
POLL_INTERVAL_SECONDS = 0.40  # 400 ms live telemetry polling
HISTORY_MAX_POINTS = 120
EVENT_LOG_MAX_ROWS = 40
SWEEP_DEGREES_PER_SECOND = 90.0  # 4 seconds per visual sweep rotation

# Illustrative sector angles (degrees clockwise from North/top)
# Hardware does NOT measure physical azimuth/bearing.
ULTRASONIC_SECTOR_DEG = 0.0
PIR_SECTOR_CENTER_DEG = 120.0
IR_SECTOR_CENTER_DEG = 240.0

CLASS_COLORS = {
    "NORMAL": "#18ff6d",
    "MOTION_EVENT": "#ffb000",
    "OBJECT_NEARBY": "#00e5ff",
    "MULTI_SENSOR_EVENT": "#ff3b3b",
}

# -----------------------------------------------------------------------------
# Page Config & Military Command-Center Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="TACTICAL RADAR SYSTEM",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

TACTICAL_CSS = """
<style>
    :root {
        --bg-dark: #050a07;
        --panel-bg: #09130d;
        --panel-border: #17492b;
        --phosphor: #18ff6d;
        --phosphor-dim: #73b88d;
        --amber: #ffb000;
        --cyan: #00e5ff;
        --alert-red: #ff4444;
    }

    .stApp {
        background-color: var(--bg-dark);
        color: #d7fbe3;
        font-family: "Consolas", "Courier New", monospace;
    }

    section[data-testid="stSidebar"] {
        background-color: #07100b;
        border-right: 1px solid #17492b;
    }

    .tac-header {
        background: linear-gradient(90deg, #07130c 0%, #0d2115 50%, #07130c 100%);
        border: 1px solid #1e6238;
        border-radius: 6px;
        padding: 12px 18px;
        margin-bottom: 12px;
        box-shadow: 0 0 18px rgba(24, 255, 109, 0.08);
    }

    .tac-title {
        font-size: 1.55rem;
        font-weight: 700;
        letter-spacing: 0.14em;
        color: #18ff6d;
        margin: 0;
        text-shadow: 0 0 10px rgba(24, 255, 109, 0.35);
    }

    .tac-subtitle {
        font-size: 0.78rem;
        color: #7cc496;
        letter-spacing: 0.08em;
        margin-top: 2px;
    }

    .tac-card {
        background-color: var(--panel-bg);
        border: 1px solid var(--panel-border);
        border-radius: 6px;
        padding: 12px 14px;
        margin-bottom: 10px;
    }

    .tac-card-title {
        font-size: 0.82rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        color: #84e8a8;
        border-bottom: 1px solid #143a24;
        padding-bottom: 5px;
        margin-bottom: 8px;
        text-transform: uppercase;
    }

    .badge-online {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 4px;
        background: rgba(24, 255, 109, 0.16);
        border: 1px solid #18ff6d;
        color: #18ff6d;
        font-weight: 700;
        font-size: 0.85rem;
        letter-spacing: 0.1em;
    }

    .badge-offline {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 4px;
        background: rgba(255, 68, 68, 0.18);
        border: 1px solid #ff4444;
        color: #ff6b6b;
        font-weight: 700;
        font-size: 0.85rem;
        letter-spacing: 0.1em;
    }

    .kv-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 4px 0;
        border-bottom: 1px dashed #11301e;
        font-size: 0.88rem;
    }

    .kv-label {
        color: #82b895;
    }

    .kv-val {
        font-weight: 700;
        color: #e4fff0;
    }

    .status-pill {
        padding: 2px 8px;
        border-radius: 3px;
        font-size: 0.78rem;
        font-weight: 700;
    }

    .pill-green { background: rgba(24, 255, 109, 0.15); color: #18ff6d; border: 1px solid #18ff6d; }
    .pill-amber { background: rgba(255, 176, 0, 0.18); color: #ffb000; border: 1px solid #ffb000; }
    .pill-cyan  { background: rgba(0, 229, 255, 0.16); color: #00e5ff; border: 1px solid #00e5ff; }
    .pill-red   { background: rgba(255, 59, 59, 0.18); color: #ff5c5c; border: 1px solid #ff5c5c; }
    .pill-muted { background: rgba(120, 150, 130, 0.14); color: #90b09c; border: 1px solid #355843; }

    .disclaimer-box {
        font-size: 0.76rem;
        color: #89b79a;
        background: #07110b;
        border-left: 3px solid #1b6b3c;
        padding: 6px 10px;
        margin-top: 6px;
    }

    div.stButton > button {
        background: linear-gradient(180deg, #5e1111 0%, #3b0909 100%);
        color: #ffdede;
        border: 1px solid #ff4444;
        font-family: "Consolas", "Courier New", monospace;
        font-weight: 700;
        letter-spacing: 0.12em;
        width: 100%;
        padding: 0.65rem 1rem;
    }

    div.stButton > button:hover {
        background: linear-gradient(180deg, #8a1616 0%, #520c0c 100%);
        border-color: #ff7777;
        color: #ffffff;
    }
</style>
"""
st.markdown(TACTICAL_CSS, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Session State Initialization
# -----------------------------------------------------------------------------
def init_state() -> None:
    defaults: dict[str, Any] = {
        "esp32_url": DEFAULT_ESP32_URL,
        "polling_enabled": True,
        "connected": False,
        "last_error": "Awaiting initial ESP32 poll...",
        "latest_data": None,
        "health_data": None,
        "last_health_poll": 0.0,
        "history": deque(maxlen=HISTORY_MAX_POINTS),
        "event_log": deque(maxlen=EVENT_LOG_MAX_ROWS),
        "last_event_signature": None,
        "fire_status_msg": "STANDBY — Manual 250 ms buzzer test ready.",
        "fire_status_level": "muted",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


init_state()


# -----------------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------------
def format_uptime(uptime_ms: int | None) -> str:
    if uptime_ms is None or uptime_ms < 0:
        return "--:--:--"
    total_sec = int(uptime_ms // 1000)
    hours = total_sec // 3600
    minutes = (total_sec % 3600) // 60
    seconds = total_sec % 60
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def format_distance_text(distance_val: float | None, valid: bool) -> str:
    if not valid or distance_val is None or distance_val < 0:
        return "INVALID"
    if distance_val > RADAR_MAX_CM:
        return f"{distance_val:.2f} cm (OUT OF RADAR RANGE)"
    return f"{distance_val:.2f} cm"


def fetch_esp32_data(base_url: str) -> tuple[dict[str, Any] | None, str | None]:
    url = f"{base_url.rstrip('/')}/api/data"
    try:
        resp = requests.get(url, timeout=0.45)
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, dict) or "uptime_ms" not in payload:
            return None, "Malformed JSON payload from /api/data"
        return payload, None
    except requests.exceptions.RequestException as exc:
        return None, f"Connection error ({exc.__class__.__name__})"
    except ValueError:
        return None, "Invalid JSON returned by ESP32"


def fetch_esp32_health(base_url: str) -> dict[str, Any] | None:
    url = f"{base_url.rstrip('/')}/api/health"
    try:
        resp = requests.get(url, timeout=0.55)
        resp.raise_for_status()
        data = resp.json()
        return data if isinstance(data, dict) else None
    except (requests.exceptions.RequestException, ValueError):
        return None


def trigger_fire_beep(base_url: str) -> tuple[str, str]:
    """Send exactly one POST /api/fire request for a 250 ms buzzer beep."""
    url = f"{base_url.rstrip('/')}/api/fire"
    try:
        resp = requests.post(url, timeout=1.0)
        try:
            body = resp.json()
        except ValueError:
            body = {}

        if resp.status_code == 200:
            msg = body.get("message", "250 ms buzzer notification accepted")
            return f"HTTP 200 OK — {msg}", "green"
        if resp.status_code == 409:
            msg = body.get("message", "Buzzer busy (409 Conflict)")
            return f"HTTP 409 BUSY — {msg}", "amber"
        return f"HTTP {resp.status_code} — {body.get('message', 'Unexpected response')}", "red"
    except requests.exceptions.RequestException as exc:
        return f"FIRE REQUEST FAILED — ESP32 unreachable ({exc.__class__.__name__})", "red"


def record_telemetry(payload: dict[str, Any]) -> None:
    now_dt = datetime.now()
    ts_str = now_dt.strftime("%H:%M:%S.%f")[:-4]

    dist = float(payload.get("distance", -1.0))
    dist_raw = float(payload.get("distance_raw", -1.0))
    valid = bool(payload.get("ultrasonic_valid", dist >= 2.0 and dist <= 400.0))

    entry = {
        "timestamp": now_dt,
        "time_str": ts_str,
        "pir": int(payload.get("pir", 0)),
        "pir_raw": int(payload.get("pir_raw", 0)),
        "pir_ready": bool(payload.get("pir_ready", False)),
        "ir": int(payload.get("ir", 0)),
        "ir_raw": int(payload.get("ir_raw", 0)),
        "distance_raw": dist_raw,
        "distance": dist,
        "ultrasonic_valid": valid,
        "distance_detected": bool(payload.get("distance_detected", False)),
        "ai_class": str(payload.get("ai_class", "NORMAL")),
        "ai_confidence": float(payload.get("ai_confidence", 0.0)),
        "ai_available": bool(payload.get("ai_available", False)),
        "sensors_involved": str(payload.get("sensors_involved", "NONE")),
    }
    st.session_state["history"].append(entry)

    # Log distinct events when sensors/AI state changes or first non-normal event appears
    sig = (
        entry["pir"],
        entry["ir"],
        entry["distance_detected"],
        entry["ai_class"],
        entry["ultrasonic_valid"],
    )
    if sig != st.session_state["last_event_signature"]:
        st.session_state["last_event_signature"] = sig

        events = []
        if entry["pir"] == 1:
            events.append("PIR_MOTION")
        if entry["ir"] == 1:
            events.append("IR_OBSTACLE")
        if entry["distance_detected"]:
            events.append("PROXIMITY_<20CM")
        if not entry["ultrasonic_valid"]:
            events.append("US_INVALID")
        elif entry["distance"] > RADAR_MAX_CM:
            events.append("US_OUT_OF_RADAR_RANGE")

        event_label = ", ".join(events) if events else "CLEAR"
        st.session_state["event_log"].appendleft(
            {
                "Time": now_dt.strftime("%H:%M:%S"),
                "Sensor Event": event_label,
                "AI Class": entry["ai_class"],
                "Confidence": f"{entry['ai_confidence'] * 100:.1f}%",
                "Distance": format_distance_text(dist, valid),
            }
        )


def build_radar_figure(
    latest: dict[str, Any] | None,
    history: list[dict[str, Any]],
    connected: bool,
) -> go.Figure:
    """Build the 0–20 cm military phosphor radar scope using Plotly Scatterpolar."""
    fig = go.Figure()

    # 1. Purely visual rotating sweep wedge + fading phosphor trail
    #    Never generates any fake targets.
    sweep_angle = (time.time() * SWEEP_DEGREES_PER_SECOND) % 360.0
    trail_slices = [
        (36, 0.03),
        (27, 0.06),
        (18, 0.11),
        (10, 0.18),
        (4, 0.28),
    ]
    for offset_deg, alpha in trail_slices:
        theta_start = (sweep_angle - offset_deg) % 360.0
        thetas = [theta_start + (offset_deg * k / 10.0) for k in range(11)]
        fig.add_trace(
            go.Scatterpolar(
                r=[0.0] + [RADAR_MAX_CM] * len(thetas) + [0.0],
                theta=[thetas[0]] + thetas + [thetas[-1]],
                mode="lines",
                fill="toself",
                fillcolor=f"rgba(24, 255, 109, {alpha:.2f})",
                line=dict(width=0),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    # Leading crisp sweep beam
    fig.add_trace(
        go.Scatterpolar(
            r=[0.0, RADAR_MAX_CM],
            theta=[sweep_angle, sweep_angle],
            mode="lines",
            line=dict(color="#62ff9c", width=2.4),
            hoverinfo="skip",
            showlegend=False,
        )
    )

    # 2. Illustrative sector guide lines (explicitly NOT physical bearing)
    # Ultrasonic primary range line at 0°
    fig.add_trace(
        go.Scatterpolar(
            r=[0.0, RADAR_MAX_CM],
            theta=[ULTRASONIC_SECTOR_DEG, ULTRASONIC_SECTOR_DEG],
            mode="lines",
            line=dict(color="rgba(24, 255, 109, 0.35)", width=1.4, dash="dot"),
            name="Ultrasonic Axis (Illustrative)",
            hoverinfo="skip",
        )
    )

    # 3. Live sensor overlays ONLY when connected to real ESP32 data
    status_banner = "LINK OFFLINE — NO LIVE TARGETS"
    banner_color = "#ff5c5c"

    if connected and latest is not None:
        dist = float(latest.get("distance", -1.0))
        valid = bool(latest.get("ultrasonic_valid", False))
        pir_active = bool(latest.get("pir_ready", False)) and int(latest.get("pir", 0)) == 1
        ir_active = int(latest.get("ir", 0)) == 1
        ai_cls = str(latest.get("ai_class", "NORMAL"))

        # Target trail (real past in-range ultrasonic points only, never > 20 cm)
        in_range_trail = [
            pt["distance"]
            for pt in history[-14:-1]
            if pt["ultrasonic_valid"] and 0.0 <= pt["distance"] <= RADAR_MAX_CM
        ]
        if in_range_trail:
            for idx, r_val in enumerate(in_range_trail):
                fade = 0.22 + 0.55 * ((idx + 1) / len(in_range_trail))
                fig.add_trace(
                    go.Scatterpolar(
                        r=[r_val],
                        theta=[ULTRASONIC_SECTOR_DEG],
                        mode="markers",
                        marker=dict(
                            size=7,
                            color=f"rgba(24, 255, 109, {fade:.2f})",
                            symbol="circle",
                        ),
                        hovertemplate=f"Trail reading: {r_val:.2f} cm<extra></extra>",
                        showlegend=(idx == len(in_range_trail) - 1),
                        name="Ultrasonic Trail",
                    )
                )

        # Live Ultrasonic Target Marker (0–20 cm ONLY)
        if not valid or dist < 0:
            status_banner = "ULTRASONIC: INVALID READING (NO TARGET PLOTTED)"
            banner_color = "#ffb000"
        elif dist > RADAR_MAX_CM:
            status_banner = f"OUT OF RADAR RANGE ({dist:.1f} cm > 20 cm)"
            banner_color = "#ffb000"
        else:
            status_banner = f"TARGET IN RADAR RANGE: {dist:.2f} cm"
            banner_color = "#18ff6d"
            # Outer target halo + crisp phosphor blip
            fig.add_trace(
                go.Scatterpolar(
                    r=[dist],
                    theta=[ULTRASONIC_SECTOR_DEG],
                    mode="markers",
                    marker=dict(
                        size=24,
                        color="rgba(24, 255, 109, 0.22)",
                        line=dict(color="#18ff6d", width=1.5),
                    ),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
            fig.add_trace(
                go.Scatterpolar(
                    r=[dist],
                    theta=[ULTRASONIC_SECTOR_DEG],
                    mode="markers+text",
                    marker=dict(size=12, color="#18ff6d", symbol="diamond"),
                    text=[f"{dist:.1f} cm"],
                    textposition="top right",
                    textfont=dict(color="#b8ffd0", size=12, family="Consolas"),
                    name="Ultrasonic Target (0–20 cm)",
                    hovertemplate=(
                        f"Ultrasonic Target<br>Distance: {dist:.2f} cm"
                        "<br>(Illustrative 0° axis; no angle measured)<extra></extra>"
                    ),
                )
            )

        # PIR Motion Indicator (Illustrative perimeter sector — NO range/bearing invented)
        if pir_active:
            pir_thetas = [PIR_SECTOR_CENTER_DEG - 22 + k * 4.4 for k in range(11)]
            fig.add_trace(
                go.Scatterpolar(
                    r=[17.5] * len(pir_thetas) + [20.0] * len(pir_thetas) + [17.5],
                    theta=pir_thetas + list(reversed(pir_thetas)) + [pir_thetas[0]],
                    mode="lines",
                    fill="toself",
                    fillcolor="rgba(255, 176, 0, 0.35)",
                    line=dict(color="#ffb000", width=2),
                    name="PIR Motion Event (Sector Indicator)",
                    hovertemplate=(
                        "PIR Motion Detected<br>Illustrative sector indicator only"
                        "<br>(PIR does not measure distance or bearing)<extra></extra>"
                    ),
                )
            )

        # IR Obstacle Indicator (Illustrative perimeter sector — NO range/bearing invented)
        if ir_active:
            ir_thetas = [IR_SECTOR_CENTER_DEG - 22 + k * 4.4 for k in range(11)]
            fig.add_trace(
                go.Scatterpolar(
                    r=[17.5] * len(ir_thetas) + [20.0] * len(ir_thetas) + [17.5],
                    theta=ir_thetas + list(reversed(ir_thetas)) + [ir_thetas[0]],
                    mode="lines",
                    fill="toself",
                    fillcolor="rgba(0, 229, 255, 0.35)",
                    line=dict(color="#00e5ff", width=2),
                    name="IR Obstacle Event (Sector Indicator)",
                    hovertemplate=(
                        "IR Obstacle Detected<br>Illustrative sector indicator only"
                        "<br>(IR does not measure distance or bearing)<extra></extra>"
                    ),
                )
            )

        # AI Fusion Perimeter Halo when non-normal
        if ai_cls == "MULTI_SENSOR_EVENT":
            ring_theta = list(range(0, 365, 5))
            fig.add_trace(
                go.Scatterpolar(
                    r=[RADAR_MAX_CM] * len(ring_theta),
                    theta=ring_theta,
                    mode="lines",
                    line=dict(color="rgba(255, 59, 59, 0.78)", width=3),
                    name="AI: MULTI_SENSOR_EVENT",
                    hoverinfo="skip",
                )
            )

    fig.update_layout(
        height=540,
        margin=dict(l=40, r=40, t=58, b=46),
        paper_bgcolor="#07110b",
        plot_bgcolor="#07110b",
        font=dict(color="#a9f5c4", family="Consolas, monospace"),
        title=dict(
            text=(
                f"<b>TACTICAL SCOPE [FIXED 0–20 cm]</b>  |  "
                f"<span style='color:{banner_color}'>{status_banner}</span>"
            ),
            x=0.5,
            xanchor="center",
            font=dict(size=14, color="#9effbe"),
        ),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.06,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(5, 12, 8, 0.85)",
            bordercolor="#17492b",
            borderwidth=1,
            font=dict(size=11, color="#c8f7d8"),
        ),
        polar=dict(
            bgcolor="#040d08",
            radialaxis=dict(
                range=[0, RADAR_MAX_CM],
                tickvals=RADAR_RINGS_CM,
                ticktext=["5 cm", "10 cm", "15 cm", "20 cm"],
                tickfont=dict(size=11, color="#5de88f"),
                gridcolor="rgba(24, 255, 109, 0.28)",
                gridwidth=1,
                linecolor="rgba(24, 255, 109, 0.45)",
                angle=45,
                tickangle=45,
            ),
            angularaxis=dict(
                direction="clockwise",
                rotation=90,
                tickvals=[0, 45, 90, 120, 180, 240, 270, 315],
                ticktext=[
                    "ULTRASONIC AXIS",
                    "45°*",
                    "90°*",
                    "PIR SECTOR*",
                    "180°*",
                    "IR SECTOR*",
                    "270°*",
                    "315°*",
                ],
                tickfont=dict(size=10, color="#5ab57b"),
                gridcolor="rgba(24, 255, 109, 0.16)",
                linecolor="#1c683a",
            ),
        ),
    )
    return fig


def build_distance_history_figure(history: list[dict[str, Any]]) -> go.Figure:
    """Plot recent received ultrasonic distances, preserving >20 cm and marking INVALID."""
    fig = go.Figure()

    if history:
        df = pd.DataFrame(history)
        valid_df = df[df["ultrasonic_valid"]]
        invalid_df = df[~df["ultrasonic_valid"]]

        if not valid_df.empty:
            fig.add_trace(
                go.Scatter(
                    x=valid_df["time_str"],
                    y=valid_df["distance"],
                    mode="lines+markers",
                    name="Filtered Distance (cm)",
                    line=dict(color="#18ff6d", width=2),
                    marker=dict(size=5, color="#18ff6d"),
                    hovertemplate="Time: %{x}<br>Distance: %{y:.2f} cm<extra></extra>",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=valid_df["time_str"],
                    y=valid_df["distance_raw"],
                    mode="lines",
                    name="Raw Ping (cm)",
                    line=dict(color="rgba(0, 229, 255, 0.45)", width=1, dash="dot"),
                    hovertemplate="Time: %{x}<br>Raw: %{y:.2f} cm<extra></extra>",
                )
            )

        if not invalid_df.empty:
            fig.add_trace(
                go.Scatter(
                    x=invalid_df["time_str"],
                    y=[0.0] * len(invalid_df),
                    mode="markers",
                    name="INVALID Echo (Marked, Not 0 cm)",
                    marker=dict(size=8, color="#ff4444", symbol="x"),
                    hovertemplate="Time: %{x}<br>Status: INVALID READING<extra></extra>",
                )
            )

    fig.add_hline(
        y=RADAR_MAX_CM,
        line_dash="dash",
        line_color="#ffb000",
        annotation_text="20 cm Radar Scope Limit",
        annotation_font_color="#ffb000",
    )

    fig.update_layout(
        height=250,
        margin=dict(l=40, r=15, t=30, b=35),
        paper_bgcolor="#07110b",
        plot_bgcolor="#040d08",
        font=dict(color="#b8f5cd", family="Consolas, monospace", size=11),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(size=10),
        ),
        xaxis=dict(
            title="Time",
            gridcolor="rgba(24, 255, 109, 0.10)",
            nticks=6,
        ),
        yaxis=dict(
            title="Distance (cm)",
            gridcolor="rgba(24, 255, 109, 0.14)",
            rangemode="nonnegative",
        ),
    )
    return fig


# -----------------------------------------------------------------------------
# Sidebar Configuration
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### RADAR LINK CONFIG")
    url_input = st.text_input(
        "ESP32 Base URL",
        value=st.session_state["esp32_url"],
        help="Default ESP32 SoftAP URL is http://192.168.4.1",
    )
    if url_input.strip():
        st.session_state["esp32_url"] = url_input.strip().rstrip("/")

    st.session_state["polling_enabled"] = st.checkbox(
        "Live Telemetry Polling (400 ms)",
        value=st.session_state["polling_enabled"],
    )

    st.markdown("---")
    st.markdown(
        "**Wi-Fi AP Credentials**\n"
        "- SSID: `TACTICAL_RADAR`\n"
        "- Pass: `12345678`\n"
        "- Host: `192.168.4.1`"
    )
    st.markdown(
        "**Radar Rules**\n"
        "- Fixed Display: `0–20 cm`\n"
        "- Rings: `5, 10, 15, 20 cm`\n"
        "- No angle/bearing claimed"
    )


# -----------------------------------------------------------------------------
# Live Polling Fragment (400 ms)
# -----------------------------------------------------------------------------
run_interval = timedelta(seconds=POLL_INTERVAL_SECONDS) if st.session_state["polling_enabled"] else None


@st.fragment(run_every=run_interval)
def render_live_command_center() -> None:
    base_url = st.session_state["esp32_url"]

    if st.session_state["polling_enabled"]:
        data, err = fetch_esp32_data(base_url)
        if data is not None:
            st.session_state["connected"] = True
            st.session_state["last_error"] = None
            st.session_state["latest_data"] = data
            record_telemetry(data)

            now_ts = time.time()
            if (now_ts - st.session_state["last_health_poll"]) >= 5.0 or st.session_state["health_data"] is None:
                health = fetch_esp32_health(base_url)
                if health is not None:
                    st.session_state["health_data"] = health
                    st.session_state["last_health_poll"] = now_ts
        else:
            st.session_state["connected"] = False
            st.session_state["last_error"] = err

    connected: bool = st.session_state["connected"]
    latest: dict[str, Any] | None = st.session_state["latest_data"] if connected else None
    health: dict[str, Any] | None = st.session_state["health_data"] if connected else None
    history_list = list(st.session_state["history"])

    # -------------------------------------------------------------------------
    # 1. SYSTEM HEADER
    # -------------------------------------------------------------------------
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    uptime_str = format_uptime(latest.get("uptime_ms")) if latest else "--:--:--"
    conn_badge = (
        '<span class="badge-online">● ESP32 ONLINE</span>'
        if connected
        else '<span class="badge-offline">● ESP32 OFFLINE</span>'
    )
    ap_info = (
        f"AP: {health.get('ssid', 'TACTICAL_RADAR')} | FW: {health.get('firmware_version', '--')} | Clients: {health.get('connected_clients', '--')}"
        if health
        else f"Target Endpoint: {base_url}"
    )

    st.markdown(
        f"""
        <div class="tac-header">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
                <div>
                    <div class="tac-title">TACTICAL RADAR SYSTEM</div>
                    <div class="tac-subtitle">DIRECT ESP32-TO-STREAMLIT TELEMETRY &amp; ON-DEVICE AI FUSION | {ap_info}</div>
                </div>
                <div style="display:flex; align-items:center; gap:18px; flex-wrap:wrap;">
                    {conn_badge}
                    <div style="text-align:right; font-size:0.86rem;">
                        <div><span style="color:#78b88f;">LOCAL TIME:</span> <b>{now_str}</b></div>
                        <div><span style="color:#78b88f;">ESP32 UPTIME:</span> <b>{uptime_str}</b></div>
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not connected:
        st.warning(
            f"ESP32 OFFLINE ({st.session_state['last_error']}). "
            f"Connect laptop Wi-Fi to SSID `TACTICAL_RADAR` and verify `{base_url}`. "
            "No live sensor readings are fabricated while disconnected."
        )

    # -------------------------------------------------------------------------
    # Main 2-Column Tactical Grid: Radar (Left) + Monitoring/AI/Control (Right)
    # -------------------------------------------------------------------------
    col_radar, col_intel = st.columns([1.45, 1.0], gap="medium")

    with col_radar:
        # 2. MAIN RADAR
        radar_fig = build_radar_figure(latest=latest, history=history_list, connected=connected)
        st.plotly_chart(radar_fig, width="stretch", config={"displayModeBar": False})
        st.markdown(
            '<div class="disclaimer-box">'
            "<b>RADAR DISPLAY SPECIFICATION:</b> Fixed <b>0–20 cm</b> range (rings at 5, 10, 15, 20 cm). "
            "*Sector markers (PIR 120°, IR 240°, Ultrasonic 0°) are illustrative labels only — "
            "the hardware measures distance and presence, NOT physical target angle or 360° bearing."
            "</div>",
            unsafe_allow_html=True,
        )

    with col_intel:
        # 3. SENSOR MONITORING
        if connected and latest is not None:
            pir_ready = bool(latest.get("pir_ready", False))
            pir_val = int(latest.get("pir", 0))
            pir_raw = int(latest.get("pir_raw", 0))
            warmup_ms = int(latest.get("pir_warmup_remaining_ms", 0))
            ir_val = int(latest.get("ir", 0))
            ir_raw = int(latest.get("ir_raw", 0))
            dist_raw = float(latest.get("distance_raw", -1.0))
            dist_flt = float(latest.get("distance", -1.0))
            us_valid = bool(latest.get("ultrasonic_valid", False))
            dist_det = bool(latest.get("distance_detected", False))

            pir_pill = (
                f'<span class="status-pill pill-amber">WARMING UP ({warmup_ms // 1000}s)</span>'
                if not pir_ready
                else (
                    '<span class="status-pill pill-amber">MOTION DETECTED</span>'
                    if pir_val == 1
                    else '<span class="status-pill pill-green">CLEAR</span>'
                )
            )
            ir_pill = (
                '<span class="status-pill pill-cyan">OBSTACLE DETECTED</span>'
                if ir_val == 1
                else '<span class="status-pill pill-green">CLEAR</span>'
            )
            prox_pill = (
                '<span class="status-pill pill-red">PROXIMITY &lt;20cm</span>'
                if dist_det
                else '<span class="status-pill pill-green">CLEAR</span>'
            )
            raw_dist_str = f"{dist_raw:.2f} cm" if dist_raw >= 2.0 else "INVALID"
            flt_dist_str = format_distance_text(dist_flt, us_valid)
            ready_str = "READY (PIR + IR + US)" if pir_ready else "PIR WARMUP ACTIVE"
        else:
            pir_pill = '<span class="status-pill pill-muted">OFFLINE</span>'
            ir_pill = '<span class="status-pill pill-muted">OFFLINE</span>'
            prox_pill = '<span class="status-pill pill-muted">OFFLINE</span>'
            pir_raw = "--"
            ir_raw = "--"
            raw_dist_str = "--"
            flt_dist_str = "--"
            ready_str = "DISCONNECTED"

        st.markdown(
            f"""
            <div class="tac-card">
                <div class="tac-card-title">3. Direct Sensor Monitoring</div>
                <div class="kv-row"><span class="kv-label">Sensor Readiness</span><span class="kv-val">{ready_str}</span></div>
                <div class="kv-row"><span class="kv-label">PIR Motion (Processed | Raw: {pir_raw})</span><span>{pir_pill}</span></div>
                <div class="kv-row"><span class="kv-label">IR Obstacle (Debounced | Raw: {ir_raw})</span><span>{ir_pill}</span></div>
                <div class="kv-row"><span class="kv-label">Ultrasonic Raw Ping</span><span class="kv-val">{raw_dist_str}</span></div>
                <div class="kv-row"><span class="kv-label">Ultrasonic Filtered (5-Med)</span><span class="kv-val">{flt_dist_str}</span></div>
                <div class="kv-row"><span class="kv-label">Proximity Latch (&lt;20 / &gt;22 cm)</span><span>{prox_pill}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 4. AI ANALYSIS PANEL
        if connected and latest is not None:
            ai_cls = str(latest.get("ai_class", "NORMAL"))
            ai_conf = float(latest.get("ai_confidence", 0.0)) * 100.0
            ai_avail = bool(latest.get("ai_available", False))
            ai_src = str(latest.get("ai_source", "esp32_decision_tree"))
            sensors_inv = str(latest.get("sensors_involved", "NONE"))
            cls_color = CLASS_COLORS.get(ai_cls, "#18ff6d")
            model_status_html = (
                '<span class="status-pill pill-green">MODEL ACTIVE</span>'
                if ai_avail
                else '<span class="status-pill pill-amber">FALLBACK RULES</span>'
            )
            infer_loc = "ESP32 (On-Device)"
        else:
            ai_cls = "OFFLINE"
            ai_conf = 0.0
            ai_src = "--"
            sensors_inv = "--"
            cls_color = "#7c9485"
            model_status_html = '<span class="status-pill pill-muted">OFFLINE</span>'
            infer_loc = "ESP32 (Unreachable)"

        st.markdown(
            f"""
            <div class="tac-card">
                <div class="tac-card-title">4. AI Sensor Fusion Analysis (Prediction Only)</div>
                <div class="kv-row">
                    <span class="kv-label">Predicted Event Class</span>
                    <span class="kv-val" style="color:{cls_color}; font-size:1.0rem;">{ai_cls}</span>
                </div>
                <div class="kv-row"><span class="kv-label">Confidence Score</span><span class="kv-val">{ai_conf:.1f}%</span></div>
                <div class="kv-row"><span class="kv-label">AI Model Status</span><span>{model_status_html}</span></div>
                <div class="kv-row"><span class="kv-label">Inference Location</span><span class="kv-val">{infer_loc}</span></div>
                <div class="kv-row"><span class="kv-label">Engine / Artifact</span><span class="kv-val">{ai_src}</span></div>
                <div class="kv-row"><span class="kv-label">Sensor Combination</span><span class="kv-val">{sensors_inv}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 7. MANUAL CONTROL (FIRE BUTTON)
        buzzer_busy = bool(latest.get("fire_busy", False)) if (connected and latest) else False
        buzzer_badge = (
            '<span class="status-pill pill-red">BUSY (250 ms BEEP)</span>'
            if buzzer_busy
            else ('<span class="status-pill pill-green">READY</span>' if connected else '<span class="status-pill pill-muted">OFFLINE</span>')
        )
        st.markdown(
            f"""
            <div class="tac-card">
                <div class="tac-card-title">7. Manual Notification Control</div>
                <div class="kv-row"><span class="kv-label">Active Buzzer Status (GPIO 25)</span><span>{buzzer_badge}</span></div>
                <div class="kv-row"><span class="kv-label">Last FIRE Response</span><span class="kv-val" style="font-size:0.78rem;">{st.session_state["fire_status_msg"]}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button("FIRE  (MANUAL 250ms BUZZER TEST)", key="fire_btn"):
            msg, level = trigger_fire_beep(base_url)
            st.session_state["fire_status_msg"] = msg
            st.session_state["fire_status_level"] = level
            st.rerun(scope="fragment")

    # -------------------------------------------------------------------------
    # Bottom Row: Distance History (Left) + Event History (Right)
    # -------------------------------------------------------------------------
    col_dist, col_events = st.columns([1.15, 1.0], gap="medium")

    with col_dist:
        st.markdown('<div class="tac-card"><div class="tac-card-title">6. Distance History (Actual Sensor Readings)</div></div>', unsafe_allow_html=True)
        dist_fig = build_distance_history_figure(history_list)
        st.plotly_chart(dist_fig, width="stretch", config={"displayModeBar": False})

    with col_events:
        st.markdown('<div class="tac-card"><div class="tac-card-title">5. Event History Log</div></div>', unsafe_allow_html=True)
        event_rows = list(st.session_state["event_log"])
        if event_rows:
            st.dataframe(
                pd.DataFrame(event_rows),
                width="stretch",
                hide_index=True,
                height=250,
            )
        else:
            st.info("No real sensor events received yet.")


render_live_command_center()
