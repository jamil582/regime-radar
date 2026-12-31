"""Export the dashboard as a static site, so it can be hosted without a server or an API key.

    COHERE_API_KEY=... python -m scripts.export_static --record   # save real model responses
    python -m scripts.export_static --out _site                   # build the site from them

Recording runs the app once on the bundled sample data with the real Cohere models and saves every
response the dashboard needs in data/recorded_demo.json, which is committed. web/static-api.js
answers the dashboard's API calls from that file. Without a recording, the mock models are used.
"""
from __future__ import annotations

import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from radar.config import DATA_DIR, settings

settings.demo = True  # bundled sample data only; --record is the one path that calls the API

from radar import agent  # noqa: E402
from radar.cohere_api import CohereClient, telemetry  # noqa: E402
from radar.pipeline import Radar  # noqa: E402
from radar.server import WEB, _json_default  # noqa: E402

RECORDING = DATA_DIR / "recorded_demo.json"

SEARCHES = [
    "energy costs from the Middle East conflict",
    "who is lending money to AI labs?",
    "gold as a safe haven",
    "Fed rate hikes and Treasury yields",
    "memory chip supply",
]


def build_payload(client=None) -> dict:
    """Compute every response. Uses the mock models unless a real client is passed."""
    radar = Radar(client)
    radar.refresh()

    def search(q):
        return [dict(radar.public_doc(h.doc), score=round(h.score, 4)) for h in radar.search(q, k=15)]

    def each(fn, keys):
        return dict(zip(keys, pool.map(fn, keys)))

    with ThreadPoolExecutor(4) as pool:
        briefing = pool.submit(radar.get_briefing)
        payload = {
            "drift": each(radar.risk_drift, radar.filing_tickers()),
            "search": each(search, SEARCHES),
            "ask": each(lambda q: agent.ask(radar.client, radar, q), agent.SUGGESTIONS),
            "briefing": briefing.result(),
        }
    payload["snapshot"] = dict(radar.snapshot(), recorded=client is not None)
    payload["telemetry"] = telemetry.summary()
    return payload


def record() -> None:
    if not settings.api_key:
        raise SystemExit("Set COHERE_API_KEY to record real model responses.")
    payload = build_payload(CohereClient())
    RECORDING.write_text(json.dumps(payload, default=_json_default, ensure_ascii=False, indent=1), encoding="utf-8")


def export(out: Path) -> None:
    shutil.copytree(WEB, out, dirs_exist_ok=True)
    payload = json.loads(RECORDING.read_text(encoding="utf-8")) if RECORDING.exists() else build_payload()
    (out / "demo-data.json").write_text(json.dumps(payload, default=_json_default), encoding="utf-8")
    index = out / "index.html"
    html = index.read_text(encoding="utf-8")
    tag = '<script src="app.js"></script>'
    if tag not in html:
        raise RuntimeError("web/index.html no longer loads app.js the way the exporter expects")
    index.write_text(html.replace(tag, '<script src="static-api.js"></script>\n' + tag), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("_site"))
    ap.add_argument("--record", action="store_true", help="call the real models and save their responses")
    args = ap.parse_args()
    if args.record:
        record()
        print(f"Recorded {RECORDING}")
        return
    export(args.out)
    print(f"Static demo written to {args.out}/")


if __name__ == "__main__":
    main()
