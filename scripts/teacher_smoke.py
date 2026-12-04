"""REQ-L2 step 5: smoke-test the teacher endpoint (tool call + reasoning + cached tokens).
usage: python3 scripts/teacher_smoke.py [base_url]   -> writes logs/teacher_smoke.json
stdlib only."""
import json, sys, time, urllib.request, pathlib

REPO = pathlib.Path(__file__).resolve().parents[1]
BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
KEY = (REPO / "secrets/teacher_api_key").read_text().strip()

body = {
    "model": "teacher",
    "messages": [
        {"role": "system", "content": "You are a helpful assistant. " + "Use tools when they help. " * 200},
        {"role": "user", "content": "What is the weather in Paris right now? Use the tool."},
    ],
    "tools": [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
    }],
    "max_tokens": 2048,
    "temperature": 0.6,
}


def call():
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.load(r)
    return out, time.time() - t


r1, t1 = call()
r2, t2 = call()  # identical prompt -> should hit prefix cache
msg = r2["choices"][0]["message"]
checks = {
    "has_reasoning": bool(msg.get("reasoning_content") or msg.get("reasoning")),
    "has_tool_calls": bool(msg.get("tool_calls")),
    "first_cached_tokens": ((r1["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")),
    "repeat_cached_tokens": ((r2["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")),
    "prompt_tokens": r2["usage"]["prompt_tokens"],
    "latency_s": [round(t1, 2), round(t2, 2)],
}
(REPO / "logs").mkdir(exist_ok=True)
(REPO / "logs/teacher_smoke.json").write_text(json.dumps({"checks": checks, "first_response": r1, "repeat_response": r2}, indent=2))
print(json.dumps(checks, indent=2))
