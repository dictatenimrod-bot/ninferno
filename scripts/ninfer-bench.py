#!/usr/bin/env python3
import json, sys, time, urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8093/v1"
LABEL = sys.argv[2] if len(sys.argv) > 2 else "run"

def post(path, payload, timeout=600):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = json.loads(r.read())
    return body, time.time() - t0

def chat(messages, max_tokens=256, tools=None, temp=0):
    p = {"model": "nemochonk-nano", "messages": messages, "max_tokens": max_tokens,
         "temperature": temp, "reasoning_effort": "low"}
    if tools: p["tools"] = tools
    return post("/chat/completions", p)

out = {"label": LABEL}
# warmup + short decode
try:
    b, dt = chat([{"role": "user", "content": "Write a haiku about a lighthouse."}], 128)
    u = b.get("usage", {})
    out["short"] = {"sec": round(dt, 2), "usage": u,
                    "text": b["choices"][0]["message"].get("content", "")[:200]}
    print("short", out["short"], flush=True)
except Exception as e:
    out["short"] = {"error": str(e)}; print("short ERR", e, flush=True)

# long decode code
try:
    b, dt = chat([{"role": "user", "content": "Write a Python LRU cache class with TTL expiry and unit tests. Code only, no explanation."}], 512)
    u = b.get("usage", {})
    ct = u.get("completion_tokens", 0)
    out["code512"] = {"sec": round(dt, 2), "usage": u, "tok_s_wall": round(ct / dt, 1) if dt else None,
                      "text_head": b["choices"][0]["message"].get("content", "")[:300]}
    print("code512", out["code512"], flush=True)
except Exception as e:
    out["code512"] = {"error": str(e)}; print("code ERR", e, flush=True)

# prefill sizes: repeated document, ask summary word
doc_unit = ("The quick brown fox jumps over the lazy dog near the river bank. "
            "Engineers measured the system carefully and recorded every result in the log book. ")
for target in (3000, 32000):
    reps = max(1, target // 28)
    doc = doc_unit * reps
    try:
        b, dt = chat([{"role": "user", "content": doc + "\n\nReply with only the word DONE."}], 64)
        u = b.get("usage", {})
        pt = u.get("prompt_tokens", 0)
        out[f"prefill{target}"] = {"sec": round(dt, 2), "usage": u,
                                   "prompt_tok_s_wall": round(pt / dt) if dt else None,
                                   "text": b["choices"][0]["message"].get("content", "")[:100]}
        print(f"prefill{target}", out[f"prefill{target}"], flush=True)
    except Exception as e:
        out[f"prefill{target}"] = {"error": str(e)}; print("prefill ERR", e, flush=True)

# tool call
tools = [{"type": "function", "function": {
    "name": "get_weather", "description": "Get weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                   "required": ["city"], "additionalProperties": False}}}]
try:
    b, dt = chat([{"role": "user", "content": "What is the weather in Chicago? Use the tool."}], 256, tools=tools)
    m = b["choices"][0]["message"]
    out["tool"] = {"sec": round(dt, 2), "finish": b["choices"][0].get("finish_reason"),
                   "tool_calls": m.get("tool_calls"), "content": (m.get("content") or "")[:200]}
    print("tool", out["tool"], flush=True)
    # tool result roundtrip
    if m.get("tool_calls"):
        tc = m["tool_calls"][0]
        msgs = [{"role": "user", "content": "What is the weather in Chicago? Use the tool."},
                {"role": "assistant", "content": m.get("content"), "tool_calls": m["tool_calls"]},
                {"role": "tool", "tool_call_id": tc.get("id", "call_0"), "content": "{\"temp_f\": 41, \"condition\": \"windy\"}"}]
        b2, dt2 = chat(msgs, 256, tools=tools)
        out["tool_roundtrip"] = {"sec": round(dt2, 2),
                                 "text": b2["choices"][0]["message"].get("content", "")[:300]}
        print("tool_roundtrip", out["tool_roundtrip"], flush=True)
except Exception as e:
    out["tool"] = {"error": str(e)}; print("tool ERR", e, flush=True)

# vision (errors expected when server started without --vision)
try:
    png = "iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAb0lEQVR4nO3PAQkAAAyEwO9feoshgnABdLep8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3IPanc8OLDQitxAAAAAElFTkSuQmCC"
    msgs = [{"role": "user", "content": [
        {"type": "text", "text": "What color is this image? Reply with only the color name."},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png}}]}]
    b, dt = chat(msgs, 128)
    out["vision"] = {"sec": round(dt, 2), "usage": b.get("usage", {}),
                     "text": b["choices"][0]["message"].get("content", "")[:200]}
    print("vision", out["vision"], flush=True)
except Exception as e:
    out["vision"] = {"error": str(e)[:300]}; print("vision ERR", e, flush=True)

print("RESULT_JSON", json.dumps(out))
