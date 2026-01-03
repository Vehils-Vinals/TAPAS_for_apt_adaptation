# src/01_parse_sysmon.py
import argparse
import pandas as pd
import xml.etree.ElementTree as ET

NS = {"e": "http://schemas.microsoft.com/win/2004/08/events/event"}

def parse_sysmon_xml_line(line: str):
    line = line.strip()
    if not line.startswith("<Event"):
        return None
    try:
        root = ET.fromstring(line)
    except ET.ParseError:
        return None

    eid = root.findtext("e:System/e:EventID", default=None, namespaces=NS)
    host = root.findtext("e:System/e:Computer", default=None, namespaces=NS)

    ts = None
    tc = root.find("e:System/e:TimeCreated", NS)
    if tc is not None:
        ts = tc.attrib.get("SystemTime")

    event_data = {}
    for d in root.findall("e:EventData/e:Data", NS):
        name = d.attrib.get("Name")
        if name:
            event_data[name] = (d.text or "").strip()

    return {
        "ts": ts,
        "host": host,
        "event_id": int(eid) if eid and eid.isdigit() else None,
        "image": event_data.get("Image"),
        "command_line": event_data.get("CommandLine"),
        "user": event_data.get("User"),
        "pid": event_data.get("ProcessId") or event_data.get("ProcessID"),
        "ppid": event_data.get("ParentProcessId"),
        "parent_image": event_data.get("ParentImage"),
        "target_filename": event_data.get("TargetFilename"),
        "target_image": event_data.get("TargetImage"),
        "granted_access": event_data.get("GrantedAccess"),
    }

def parse_file(path: str) -> pd.DataFrame:
    rows = []
    with open(path, "r", errors="ignore") as f:
        for line in f:
            r = parse_sysmon_xml_line(line)
            if r:
                rows.append(r)

    if not rows:
        raise RuntimeError("Aucun event Sysmon parsé — vérifie le format du fichier.")

    df = pd.DataFrame(rows)
    df["ts"] = pd.to_datetime(df["ts"], errors="coerce", utc=True)
    df = df.dropna(subset=["ts", "host", "event_id"])
    df = df.sort_values("ts").reset_index(drop=True)
    df["pid"] = df["pid"].astype("string")
    df["ppid"] = df["ppid"].astype("string")
    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_path", required=True)
    ap.add_argument("--out_path", required=True)
    args = ap.parse_args()

    df = parse_file(args.in_path)
    print("[OK] events:", len(df))
    print("[OK] time span:", df["ts"].min(), "->", df["ts"].max())
    df.to_parquet(args.out_path, index=False)
    print("[OK] saved:", args.out_path)

if __name__ == "__main__":
    main()
