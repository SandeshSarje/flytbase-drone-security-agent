
import json, sqlite3, os
from datetime import datetime, timedelta
from collections import Counter, defaultdict

def assign_zone(lat, lon, lat_min, lat_max, lon_min, lon_max):
    """Map real AU-AIR GPS bounds into 4 readable property geofence zones."""
    lat_mid = (lat_min + lat_max) / 2.0
    lon_mid = (lon_min + lon_max) / 2.0
    if lat >= lat_mid and lon < lon_mid:
        return "Main Gate"
    elif lat >= lat_mid and lon >= lon_mid:
        return "Garage"
    elif lat < lat_mid and lon < lon_mid:
        return "Service Road"
    else:
        return "Perimeter"

def is_after_hours(dt):
    return dt.hour >= 22 or dt.hour < 5

def init_db(db_path):
    if os.path.exists(db_path):
        os.remove(db_path)
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE frames (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source TEXT,
            frame_id INTEGER,
            timestamp TEXT,
            clock_hhmm TEXT,
            zone TEXT,
            latitude REAL,
            longitude REAL,
            altitude_m REAL,
            objects_json TEXT,
            description TEXT,
            image_name TEXT,
            is_keyframe INTEGER,
            vehicle_sig TEXT
        )
    """)
    cur.execute("""
        CREATE TABLE alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source TEXT,
            rule_id TEXT,
            alert_name TEXT,
            severity TEXT,
            timestamp TEXT,
            zone TEXT,
            message TEXT,
            recommendation TEXT,
            frame_id INTEGER
        )
    """)
    conn.commit()
    return conn

def format_caption(zone, counts, clock_hhmm, alt_m, custom_desc=None):
    if custom_desc:
        return custom_desc
    if not counts:
        return f"No objects detected at {zone} ({clock_hhmm}, alt {alt_m:.1f}m)."
    parts = [f"{v} {k}{'s' if v > 1 else ''}" for k, v in sorted(counts.items(), key=lambda x: -x[1])]
    return f"{', '.join(parts)} spotted at {zone}, {clock_hhmm} (alt {alt_m:.1f}m)."

def run_pipeline(frames, source_name, conn, use_gating=True, use_cooldown=True):
    cur = conn.cursor()
    prev_counts = None
    prev_alt = None
    prev_zone = None

    # Temporal state
    human_dwell_start = {}       # zone -> first seen dt
    human_dwell_hits = Counter() # zone -> count
    vehicle_seen_times = defaultdict(list)  # sig -> list of (dt, zone)
    last_alert_time = {}         # (rule_id, key) -> dt

    def can_fire(rule_id, key, dt, cooldown_min):
        if not use_cooldown:
            return True
        prev = last_alert_time.get((rule_id, key))
        if prev is None or (dt - prev) >= timedelta(minutes=cooldown_min):
            last_alert_time[(rule_id, key)] = dt
            return True
        return False

    total_frames = len(frames)
    gated_processed = 0
    alerts_fired = 0

    for idx, f in enumerate(frames):
        dt = datetime.fromisoformat(f["timestamp"])
        clock_hhmm = dt.strftime("%H:%M:%S")
        zone = f["zone"]
        alt_m = float(f["altitude_m"])
        counts = f.get("objects", {})
        sig = f.get("vehicle_sig")

        # Keyframe gating: keep frame if first, zone changed, object signature changed, or altitude jumped > 3m
        is_key = 1
        if use_gating and prev_counts is not None:
            same_obj = (counts == prev_counts)
            same_zone = (zone == prev_zone)
            small_alt = (prev_alt is not None and abs(alt_m - prev_alt) <= 3.0)
            safety_bypass = is_after_hours(dt) and counts.get("Human", 0) > 0
            if same_obj and same_zone and small_alt and not safety_bypass:
                is_key = 0

        if not is_key:
            # Still store raw frame metadata for index completeness, skip heavy rules/captioning
            cur.execute("""
                INSERT INTO frames (source, frame_id, timestamp, clock_hhmm, zone, latitude, longitude,
                                    altitude_m, objects_json, description, image_name, is_keyframe, vehicle_sig)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, (source_name, f["frame_id"], f["timestamp"], clock_hhmm, zone,
                  f.get("latitude", 0.0), f.get("longitude", 0.0), alt_m,
                  json.dumps(counts), "[gated: unchanged from previous frame]",
                  f.get("image_name", ""), 0, sig))
            continue

        gated_processed += 1
        desc = format_caption(zone, counts, clock_hhmm, alt_m, f.get("description"))
        cur.execute("""
            INSERT INTO frames (source, frame_id, timestamp, clock_hhmm, zone, latitude, longitude,
                                altitude_m, objects_json, description, image_name, is_keyframe, vehicle_sig)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (source_name, f["frame_id"], f["timestamp"], clock_hhmm, zone,
              f.get("latitude", 0.0), f.get("longitude", 0.0), alt_m,
              json.dumps(counts), desc, f.get("image_name", ""), 1, sig))

        # --- Rule R1: After-Hours Loitering ---
        if counts.get("Human", 0) > 0:
            if zone not in human_dwell_start:
                human_dwell_start[zone] = dt
                human_dwell_hits[zone] = 1
            else:
                human_dwell_hits[zone] += 1
            dwell_s = (dt - human_dwell_start[zone]).total_seconds()
            if is_after_hours(dt) and zone in ("Main Gate", "Perimeter") and dwell_s >= 30 and human_dwell_hits[zone] >= 3:
                if can_fire("R1", zone, dt, cooldown_min=5):
                    cur.execute("INSERT INTO alerts (source, rule_id, alert_name, severity, timestamp, zone, message, recommendation, frame_id) VALUES (?,?,?,?,?,?,?,?,?)",
                        (source_name, "R1", "After-Hours Loitering", "Critical", f["timestamp"], zone,
                         f"Person loitering at {zone}, {clock_hhmm} (dwell {int(dwell_s)}s).",
                         "Notify security immediately, capture high-res snapshot, and keep drone hovering at safe offset.", f["frame_id"]))
                    alerts_fired += 1
        else:
            human_dwell_start.pop(zone, None)
            human_dwell_hits.pop(zone, None)

        # --- Rule R2: Restricted Perimeter Breach ---
        if zone == "Restricted Zone" and (counts.get("Human", 0) > 0 or any(counts.get(v, 0) > 0 for v in ("Car","Truck","Van","Trailer","Motorbike","Bus"))):
            if can_fire("R2", zone, dt, cooldown_min=2):
                cur.execute("INSERT INTO alerts (source, rule_id, alert_name, severity, timestamp, zone, message, recommendation, frame_id) VALUES (?,?,?,?,?,?,?,?,?)",
                    (source_name, "R2", "Restricted Perimeter Breach", "High", f["timestamp"], zone,
                     f"Unauthorized entry detected in {zone} at {clock_hhmm}.",
                     "Trigger perimeter floodlight/alarm and dispatch on-duty guard.", f["frame_id"]))
                alerts_fired += 1

        # --- Rule R3: Repeat Vehicle Visit ---
        if sig:
            hist = vehicle_seen_times[sig]
            # Only count as a new visit if > 5 minutes since previous sighting of same signature
            if not hist or (dt - hist[-1][0]) >= timedelta(minutes=5):
                hist.append((dt, zone))
            if len(hist) >= 2 and can_fire("R3", sig, dt, cooldown_min=15):
                prev_t = hist[0][0].strftime("%H:%M")
                cur.execute("INSERT INTO alerts (source, rule_id, alert_name, severity, timestamp, zone, message, recommendation, frame_id) VALUES (?,?,?,?,?,?,?,?,?)",
                    (source_name, "R3", "Repeat Vehicle Visit", "Medium", f["timestamp"], zone,
                     f"Probable repeat visit: '{sig}' entered {len(hist)} times today (first seen {prev_t}, latest {clock_hhmm} at {zone}).",
                     "Verify against authorized visitor log or whitelist vehicle.", f["frame_id"]))
                alerts_fired += 1

        # --- Rule R4: After-Hours Unscheduled Vehicle ---
        if is_after_hours(dt) and zone in ("Garage", "Main Gate") and any(counts.get(v, 0) > 0 for v in ("Truck", "Van", "Trailer")):
            if can_fire("R4", zone, dt, cooldown_min=5):
                cur.execute("INSERT INTO alerts (source, rule_id, alert_name, severity, timestamp, zone, message, recommendation, frame_id) VALUES (?,?,?,?,?,?,?,?,?)",
                    (source_name, "R4", "After-Hours Unscheduled Vehicle", "High", f["timestamp"], zone,
                     f"Heavy vehicle detected at {zone} after hours ({clock_hhmm}).",
                     "Cross-check delivery manifest and verify visually before granting access.", f["frame_id"]))
                alerts_fired += 1

        # --- Rule R5: Drone / Sensor Anomaly (rapid altitude drop > 10m) ---
        if prev_alt is not None and (prev_alt - alt_m) > 10.0:
            if can_fire("R5", "drone_alt", dt, cooldown_min=3):
                cur.execute("INSERT INTO alerts (source, rule_id, alert_name, severity, timestamp, zone, message, recommendation, frame_id) VALUES (?,?,?,?,?,?,?,?,?)",
                    (source_name, "R5", "Drone Altitude Anomaly", "Warning", f["timestamp"], zone,
                     f"Rapid altitude drop from {prev_alt:.1f}m to {alt_m:.1f}m at {clock_hhmm} ({zone}).",
                     "Check drone battery/link health and confirm safe clearance.", f["frame_id"]))
                alerts_fired += 1

        prev_counts = counts
        prev_alt = alt_m
        prev_zone = zone

    conn.commit()
    return {"total_frames": total_frames, "processed_keyframes": gated_processed, "alerts_fired": alerts_fired}

def search_frames(conn, source_name, object_filter=None, zone_filter=None, text_query=None):
    q = "SELECT frame_id, clock_hhmm, zone, altitude_m, objects_json, description, image_name FROM frames WHERE source=?"
    params = [source_name]
    if zone_filter:
        q += " AND zone=?"
        params.append(zone_filter)
    rows = conn.execute(q, params).fetchall()
    out = []
    for r in rows:
        objs = json.loads(r[4])
        if object_filter and objs.get(object_filter, 0) == 0:
            continue
        if text_query and text_query.lower() not in r[5].lower() and text_query.lower() not in r[4].lower():
            continue
        out.append({"frame_id": r[0], "time": r[1], "zone": r[2], "alt_m": r[3], "objects": objs, "description": r[5], "image_name": r[6]})
    return out

def one_sentence_summary(conn, source_name):
    rows = conn.execute("SELECT objects_json, zone, altitude_m FROM frames WHERE source=? AND is_keyframe=1", (source_name,)).fetchall()
    total_objs = Counter()
    zones = Counter()
    alts = []
    for r in rows:
        total_objs.update(json.loads(r[0]))
        zones[r[1]] += 1
        alts.append(r[2])
    alert_cnt = conn.execute("SELECT COUNT(*) FROM alerts WHERE source=?", (source_name,)).fetchone()[0]
    top_zone = zones.most_common(1)[0][0] if zones else "property"
    top_obj = ", ".join(f"{k} ({v})" for k, v in total_objs.most_common(3)) if total_objs else "no objects"
    return (f"Across {len(rows)} analyzed keyframes (alt {min(alts):.1f}–{max(alts):.1f}m), "
            f"the drone monitored {len(zones)} zones (busiest: {top_zone}), logged primarily {top_obj}, "
            f"and raised {alert_cnt} security/safety alert(s).")
