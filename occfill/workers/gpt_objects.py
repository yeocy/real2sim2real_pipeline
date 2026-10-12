"""
Object list from GPT for the fallback detector (any python 3; stdlib only; key from $OPENAI_API_KEY in the request
header only). Optional cost log / stop: $OCCFILL_GPT_LEDGER, $OCCFILL_GPT_STOP_USD (gpt-5.1 prices).
python gpt_objects.py <image.png> <model> <out.json>   -> {"objects": [...]}
"""
import base64
import json
import os
import sys
import time
import urllib.request

IMG, MODEL, OUT = sys.argv[1:4]
LEDGER, STOP = os.environ.get("OCCFILL_GPT_LEDGER"), float(os.environ.get("OCCFILL_GPT_STOP_USD", "1.0"))
if LEDGER and os.path.exists(LEDGER):
    tot = sum(json.loads(l)["usd"] for l in open(LEDGER) if l.strip())
    if tot >= STOP:
        sys.exit(f"GPT budget stop: ledger total ${tot:.4f} >= ${STOP}")
t0 = time.time()
PROMPT = ("Return JSON {\"objects\": [...]} listing short names (1-3 words) of every separate object visible in the "
          "image, one entry per object, as a text detector would need them (e.g. \"cooking pot\", \"ketchup bottle\"). "
          "Include food or contents only if they form a separate visible object. Do not include walls, floors, ceiling. "
          "Return only JSON.")
b64 = base64.b64encode(open(IMG, "rb").read()).decode()
payload = {"model": MODEL, "input": [{"role": "user", "content": [
    {"type": "input_text", "text": PROMPT}, {"type": "input_image", "image_url": f"data:image/png;base64,{b64}", "detail": "high"}]}],
    "store": False}
req = urllib.request.Request("https://api.openai.com/v1/responses", data=json.dumps(payload).encode(),
                             headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}", "Content-Type": "application/json"},
                             method="POST")
with urllib.request.urlopen(req, timeout=300) as r:
    doc = json.loads(r.read().decode())
text = "".join(c["text"] for o in doc.get("output", []) if o.get("type") == "message"
               for c in o.get("content", []) if c.get("type") == "output_text")
res = json.loads(text[text.find("{"):text.rfind("}") + 1])
res["usage"] = doc.get("usage", {})
if LEDGER:
    u = res["usage"]
    cached = (u.get("input_tokens_details") or {}).get("cached_tokens", 0) or 0
    usd = ((u.get("input_tokens", 0) - cached) * 1.25 + cached * 0.125 + u.get("output_tokens", 0) * 10.0) / 1e6
    with open(LEDGER, "a") as f:
        f.write(json.dumps({"t": time.strftime("%H:%M:%S"), "tag": "occfill_gpt_objects", "model": MODEL, "input": u.get("input_tokens"),
                            "cached": cached, "output": u.get("output_tokens"), "usd": round(usd, 5), "s": round(time.time() - t0, 1)}) + "\n")
json.dump(res, open(OUT, "w"), indent=2)
print("[gpt_objects]", res["objects"])
