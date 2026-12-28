
import json, os, sqlite3
from collections import Counter
from datetime import datetime
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw
import analyst_agent as aa

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "security_index.db")
VIDEO_PATH = os.path.join(BASE_DIR, "patrol_clip.mp4")
CHART_PATH = os.path.join(BASE_DIR, "report_experiments.png")
AUAIR_JSON = os.path.join(BASE_DIR, "auair_clean_slice.json")
FRAMES_DIR = os.path.join(BASE_DIR, "frames")

st.set_page_config(page_title="Drone Security Analyst Agent", page_icon="🛸", layout="wide")

SEV_COLORS = {
    "Critical": "#dc2626",
    "High": "#ea580c",
    "Medium": "#d97706",
    "Warning": "#2563eb",
}

@st.cache_data
def load_auair_bboxes():
    with open(AUAIR_JSON, "r") as f:
        raw = json.load(f)
    return {x["image_name"]: (x["image_width"], x["image_height"], x["bboxes"]) for x in raw}

def get_conn():
    return sqlite3.connect(DB_PATH)

def draw_boxes(img_path, orig_w, orig_h, bboxes):
    img = Image.open(img_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    sx, sy = img.width / orig_w, img.height / orig_h
    colors = {"Human": "#ef4444", "Truck": "#f59e0b", "Van": "#3b82f6", "Car": "#10b981", "Trailer": "#8b5cf6"}
    for b in bboxes:
        x1, y1 = b["left"] * sx, b["top"] * sy
        x2, y2 = (b["left"] + b["width"]) * sx, (b["top"] + b["height"]) * sy
        c = colors.get(b["class"], "#eab308")
        draw.rectangle([x1, y1, x2, y2], outline=c, width=2)
        draw.text((x1 + 2, max(0, y1 - 12)), b["class"], fill=c)
    return img

def answer_question(conn, source, question):
    q = question.lower().strip()
    rows = conn.execute(
        "SELECT frame_id, clock_hhmm, zone, altitude_m, objects_json, description, is_keyframe FROM frames WHERE source=?",
        (source,)
    ).fetchall()
    alerts = conn.execute(
        "SELECT rule_id, severity, timestamp, zone, message, recommendation FROM alerts WHERE source=?",
        (source,)
    ).fetchall()

    total_objs = Counter()
    zones = Counter()
    alts = []
    for r in rows:
        if r[6] == 1:
            total_objs.update(json.loads(r[4]))
            zones[r[2]] += 1
        alts.append(r[3])

    if any(k in q for k in ["alert", "loiter", "midnight", "breach", "suspicious", "danger"]):
        if not alerts:
            return f"No security or safety alerts were raised in **{source}**."
        lines = [f"- **[{a[0]} | {a[1]}]** `{a[2][11:19]}` @ **{a[3]}** — {a[4]}" for a in alerts]
        return f"**{len(alerts)} alert(s) found:**\n" + "\n".join(lines)

    for obj in ["truck", "human", "person", "car", "van", "trailer", "bicycle", "motorbike", "bus"]:
        if obj in q:
            target = "Human" if obj == "person" else obj.capitalize()
            hits = [r for r in rows if json.loads(r[4]).get(target, 0) > 0]
            if not hits:
                return f"No `{target}` detections were logged in **{source}**."
            sample = "\n".join(f"- Frame `{h[0]}` (`{h[1]}`, **{h[2]}**, alt `{h[3]:.1f}m`): {h[5]}" for h in hits[:6])
            extra = f"\n*(showing first 6 of {len(hits)} matching frames)*" if len(hits) > 6 else ""
            return f"**{len(hits)} frame(s)** contained `{target}`:\n{sample}{extra}"

    if any(k in q for k in ["altitude", "height", "high", "low"]):
        return f"Drone altitude ranged from **{min(alts):.1f} m** to **{max(alts):.1f} m** (mean **{sum(alts)/len(alts):.1f} m**)."

    if any(k in q for k in ["object", "what", "seen", "detect", "summary"]):
        obj_txt = ", ".join(f"**{k}**: {v}" for k, v in total_objs.most_common()) or "none"
        return (f"Across **{sum(1 for r in rows if r[6]==1)} keyframes** in **{source}**, "
                f"the agent detected {obj_txt}. Monitored zones: "
                f"{', '.join(f'{k} ({v})' for k, v in zones.most_common())}. Alerts raised: **{len(alerts)}**.")

    return ("I can answer grounded questions from the indexed logs — try asking: "
            "*'What objects were in the video?'*, *'Show all truck events'*, "
            "*'Any loitering or midnight alerts?'*, or *'What was the altitude range?'*.")

# --- Sidebar ---
st.sidebar.title("🛸 FlytBase Security Agent")
dataset_label = st.sidebar.radio(
    "Active Stream",
    ["AU-AIR Real Drone Patrol (Day)", "Synthetic 24h Edge-Case Pack"],
)
source = "auair" if "AU-AIR" in dataset_label else "synthetic"
st.sidebar.markdown("---")
st.sidebar.subheader("Test a Live Dynamic Event")
with st.sidebar.form("live_test"):
    ev_zone = st.selectbox("Zone", ["Main Gate", "Garage", "Restricted Zone", "Perimeter", "Service Road"])
    ev_time = st.text_input("Time (HH:MM)", "00:05")
    ev_obj = st.selectbox("Object", ["Human", "Truck", "Van", "Car", "Trailer"])
    ev_alt_drop = st.checkbox("Simulate sudden altitude drop (-15m)")
    submitted = st.form_submit_button("Check Alert Rules")

if submitted:
    hh = int(ev_time.split(":")[0]) if ":" in ev_time else 12
    after_hrs = (hh >= 22 or hh < 5)
    triggered = []
    if ev_zone == "Restricted Zone":
        triggered.append("R2 (High) — Restricted Perimeter Breach")
    if after_hrs and ev_obj == "Human" and ev_zone in ("Main Gate", "Perimeter"):
        triggered.append("R1 (Critical if dwell ≥30s) — After-Hours Loitering watch")
    if after_hrs and ev_obj in ("Truck", "Van", "Trailer") and ev_zone in ("Garage", "Main Gate"):
        triggered.append("R4 (High) — After-Hours Unscheduled Vehicle")
    if ev_alt_drop:
        triggered.append("R5 (Warning) — Rapid Altitude Drop Anomaly")
    if triggered:
        st.sidebar.error("Would trigger:\n- " + "\n- ".join(triggered))
    else:
        st.sidebar.success("Routine activity — logged quietly, no alert raised.")

# --- Main data load ---
conn = get_conn()
frames_df = pd.read_sql_query(
    "SELECT frame_id, clock_hhmm, zone, altitude_m, objects_json, description, image_name, is_keyframe FROM frames WHERE source=? ORDER BY frame_id",
    conn, params=(source,)
)
alerts_df = pd.read_sql_query(
    "SELECT rule_id, alert_name, severity, timestamp, zone, message, recommendation, frame_id FROM alerts WHERE source=? ORDER BY id",
    conn, params=(source,)
)
summary_text = aa.one_sentence_summary(conn, source)

# --- Header & KPIs ---
st.title("Drone Security Analyst Agent")
st.caption("Multi-modal UAV video + real flight telemetry fusion · Stateful R1–R5 alerting · SQLite frame-by-frame index")
st.info(f"**AI One-Sentence Summary:** {summary_text}")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Frames Indexed", len(frames_df))
k2.metric("Keyframes Analyzed", int(frames_df["is_keyframe"].sum()))
k3.metric("Alerts Fired", len(alerts_df))
crit_cnt = int((alerts_df["severity"] == "Critical").sum()) if len(alerts_df) else 0
k4.metric("Altitude Range", f"{frames_df['altitude_m'].min():.1f}–{frames_df['altitude_m'].max():.1f} m", f"{crit_cnt} Critical")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Overview & Video", "Alerts & Actions", "Frame Index Search", "Analyst Q&A", "Experiments"
])

with tab1:
    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.subheader("Patrol Video Feed (AU-AIR Sequence 20190906150731)")
        if os.path.exists(VIDEO_PATH):
            st.video(VIDEO_PATH)
        st.caption("Synced to real Parrot Bebop 2 flight telemetry (latitude, longitude, altitude, velocity, attitude).")
    with c2:
        st.subheader("Object Counts (Keyframes)")
        counts = Counter()
        for _, row in frames_df[frames_df["is_keyframe"] == 1].iterrows():
            counts.update(json.loads(row["objects_json"]))
        if counts:
            st.bar_chart(pd.DataFrame.from_dict(counts, orient="index", columns=["Count"]).sort_values("Count", ascending=False))
        st.subheader("Drone Altitude Telemetry (m)")
        st.line_chart(frames_df.set_index("frame_id")["altitude_m"])

with tab2:
    st.subheader(f"Security & Safety Alerts ({len(alerts_df)})")
    if alerts_df.empty:
        st.success("0 false alerts on routine daytime AU-AIR patrol. Switch the sidebar to **Synthetic 24h Edge-Case Pack** to inspect R1–R5 incidents (including `00:01` midnight loitering).")
    else:
        for _, a in alerts_df.iterrows():
            color = SEV_COLORS.get(a["severity"], "#475569")
            st.markdown(
                f"""<div style="border-left:5px solid {color}; padding:10px 14px; margin-bottom:10px; background:#f8fafc; border-radius:6px;">
                <strong style="color:{color};">[{a['rule_id']} · {a['severity']}] {a['alert_name']}</strong>
                &nbsp;|&nbsp; <code>{str(a['timestamp'])[11:19]}</code> @ <strong>{a['zone']}</strong><br/>
                <span>{a['message']}</span><br/>
                <small><b>Recommended Action:</b> {a['recommendation']}</small>
                </div>""",
                unsafe_allow_html=True,
            )

with tab3:
    st.subheader("Frame-by-Frame Index Search")
    fc1, fc2, fc3 = st.columns(3)
    obj_filter = fc1.selectbox("Filter by Object", ["All", "Human", "Car", "Truck", "Van", "Trailer", "Bicycle", "Motorbike", "Bus"])
    zone_filter = fc2.selectbox("Filter by Zone", ["All"] + sorted(frames_df["zone"].unique().tolist()))
    text_q = fc3.text_input("Keyword search", "")

    filtered = frames_df.copy()
    if obj_filter != "All":
        filtered = filtered[filtered["objects_json"].apply(lambda s: json.loads(s).get(obj_filter, 0) > 0)]
    if zone_filter != "All":
        filtered = filtered[filtered["zone"] == zone_filter]
    if text_q.strip():
        tq = text_q.strip().lower()
        filtered = filtered[filtered["description"].str.lower().str.contains(tq) | filtered["objects_json"].str.lower().str.contains(tq)]

    st.write(f"Showing **{len(filtered)}** matching frame(s).")
    st.dataframe(filtered[["frame_id", "clock_hhmm", "zone", "altitude_m", "description"]], use_container_width=True, height=280)

    if source == "auair" and len(filtered) > 0:
        bbox_map = load_auair_bboxes()
        pick_id = st.selectbox("Inspect Frame with Bounding Boxes", filtered["frame_id"].tolist()[:40])
        row = filtered[filtered["frame_id"] == pick_id].iloc[0]
        img_path = os.path.join(FRAMES_DIR, row["image_name"])
        if os.path.exists(img_path) and row["image_name"] in bbox_map:
            ow, oh, bbs = bbox_map[row["image_name"]]
            st.image(draw_boxes(img_path, ow, oh, bbs), caption=f"Frame {pick_id} · {row['clock_hhmm']} · {row['zone']} · alt {row['altitude_m']:.1f}m", width=640)

with tab4:
    st.subheader("Ask the Analyst Agent (Grounded in Indexed Logs)")
    st.caption("Examples: `What objects were in the video?` · `Show all truck events` · `Any loitering or midnight alerts?` · `What was the altitude range?`")
    user_q = st.text_input("Your question:", "What objects were in the video?")
    if user_q:
        st.markdown(answer_question(conn, source, user_q))

with tab5:
    st.subheader("Experiments & Ablation Results")
    st.markdown("""
    - **Safety-Aware Fix (Key Discovery):** Our initial naive keyframe gate dropped stationary consecutive frames (`same_obj, same_zone, Δalt ≤ 3m`) — which **silently swallowed the Critical R1 midnight loitering alert**. Adding an *after-hours Human safety bypass* restored **5/5 true incident detection (8/8 tests passed)**.
    - **Keyframe Gating (AU-AIR):** `120 → 108` keyframes processed (**10.0% saved** even on active moving traffic; stationary night patrols save far more).
    - **Cooldown Deduplication:** Reduced synthetic alerts from **8 → 5** (**37.5% spam reduction**, eliminating duplicate `R1` and `R4` alerts).
    """)
    if os.path.exists(CHART_PATH):
        st.image(CHART_PATH, use_container_width=True)

conn.close()
