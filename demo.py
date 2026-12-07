"""Route one message with the MOCK model.  python demo.py "Where is my hall ticket?" --prompt v2"""
import argparse
import json

from assistant.mock_model import MockModel
from assistant.pipeline import route_message

ap = argparse.ArgumentParser(description="Student service desk router (offline MOCK model)")
ap.add_argument("message")
ap.add_argument("--prompt", choices=["v1", "v2"], default="v2")
a = ap.parse_args()
r = route_message(a.message, MockModel(), a.prompt)
print(json.dumps({"mode": "MOCK (simulated response, not LLM output)", "status": r.status,
                  "record": r.record, "errors": r.errors}, indent=2))
