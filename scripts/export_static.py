"""Export the offline demo as a static site, so it can be hosted without a server or an API key.

    python -m scripts.export_static --out _site

Every response the dashboard needs is computed once by the real app code in demo mode and written
to demo-data.json. web/static-api.js then answers the dashboard's API calls from that file.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from radar.config import settings

settings.demo = True  # never call the API or publish live data, even if a key is configured

from radar import agent  # noqa: E402
from radar.cohere_api import telemetry  # noqa: E402
from radar.pipeline import Radar  # noqa: E402
from radar.server import WEB, _json_default  # noqa: E402

SEARCHES = [
    "energy costs from the Middle East conflict",
    "who is lending money to AI labs?",
    "gold as a safe haven",
    "Fed rate hikes and Treasury yields",
    "memory chip supply",
]


def build_payload() -> dict:
    radar = Radar()
    radar.refresh()
    payload = {
        "snapshot": radar.snapshot(),
        "briefing": radar.get_briefing(),
        "drift": {t: radar.risk_drift(t) for t in radar.filing_tickers()},
        "search": {q: [dict(radar.public_doc(h.doc), score=round(h.score, 4)) for h in radar.search(q, k=15)]
                   for q in SEARCHES},
        "ask": {q: agent.ask(radar.client, radar, q) for q in agent.SUGGESTIONS},
    }
    payload["telemetry"] = telemetry.summary()
    return payload


def export(out: Path) -> None:
    shutil.copytree(WEB, out, dirs_exist_ok=True)
    (out / "demo-data.json").write_text(json.dumps(build_payload(), default=_json_default))
    index = out / "index.html"
    html = index.read_text(encoding="utf-8")
    tag = '<script src="app.js"></script>'
    if tag not in html:
        raise RuntimeError("web/index.html no longer loads app.js the way the exporter expects")
    index.write_text(html.replace(tag, '<script src="static-api.js"></script>\n' + tag), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("_site"))
    args = ap.parse_args()
    export(args.out)
    print(f"Static demo written to {args.out}/")


if __name__ == "__main__":
    main()
