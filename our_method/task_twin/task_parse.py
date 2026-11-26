"""parse: 태스크 문장 + 사진 -> 태스크 물체 목록 (GPT).

결과 task.json:
  {"instruction": ..., "support_surface": "kitchen counter",
   "objects": [{"key": "mug", "name": "mug", "role": "manipulated", "sam3_prompt": "mug",
                "description": "pink mug on the counter in front of the coffee machine"}, ...]}

role
  manipulated  로봇이 잡아서 옮기는 물체. 이것만 SAM3D 로 복원하는 것이 기본 (config reconstruct_roles)
  target       목적지를 정하는 물체/기구 (그릇, 커피 머신, 빵 위에 올리기의 빵). 기본은 배경(GS)으로 남긴다
"""
import base64

from loguru import logger as log

from our_method.task_twin.common import dump, parse_json, slug

INSTRUCTIONS = (
    "You prepare a digital twin of a robot manipulation scene. From the task instruction and the photo, list the "
    "physical objects the task is about. Return only JSON."
)

PROMPT = """### Task instruction ###
{instruction}

### What to list ###
- "manipulated": every object the robot must grasp and move to complete the instruction.
- "target": every object or appliance that defines where a manipulated object goes (a receptacle, a plate, a
  basket, a coffee machine, a slice of bread to put something on). Not the table/counter itself.
Do not list the table, counter, floor, walls, cabinets or anything the instruction does not need.
If the instruction mentions several instances of the same kind (e.g. "both mugs"), list each one separately.

For each object give:
- "name": short common noun (e.g. "mug", "cheese wedge")
- "role": "manipulated" or "target"
- "sam3_prompt": 1-3 word noun phrase an open-vocabulary segmenter can find in the photo (what it looks like,
  e.g. "mug", "cheese", "bread", "coffee machine")
- "description": one sentence that tells this instance apart in the photo (color, position relative to others)

Also give "support_surface": what the manipulated objects rest on (e.g. "kitchen counter", "wooden table").

### Output format ###
{{"support_surface": "...", "objects": [{{"name": "...", "role": "...", "sam3_prompt": "...", "description": "..."}}]}}
"""


def responses_payload(gpt, text, images=(), max_tokens=2048):
    """Responses API payload: 텍스트 + 이미지(경로) 들."""
    content = [{"type": "input_text", "text": text}]
    for p in images:
        b64 = base64.b64encode(open(p, "rb").read()).decode()
        content.append({"type": "input_image", "image_url": f"data:image/png;base64,{b64}", "detail": "high"})
    return {"model": gpt.VERSIONS[gpt.version], "instructions": INSTRUCTIONS,
            "input": [{"role": "user", "content": content}], "max_output_tokens": max_tokens}


def parse_task(gpt, instruction, image_path, out_path):
    resp = gpt(responses_payload(gpt, PROMPT.format(instruction=instruction), [image_path]), verbose=True)
    if resp is None:
        raise RuntimeError("[parse] GPT 응답 없음")
    raw = parse_json(resp)
    objects, seen = [], {}
    for o in raw.get("objects", []):
        if o.get("role") not in ("manipulated", "target"):
            raise ValueError(f"[parse] 알 수 없는 role: {o}")
        base = slug(o["name"])
        seen[base] = seen.get(base, -1) + 1
        objects.append({"key": f"{base}{seen[base]}" if seen[base] else base, **o})
    # 같은 이름이 여럿이면 첫 번째에도 번호를 붙인다 (mug, mug1 -> mug0, mug1)
    for o in objects:
        if seen.get(o["key"], 0) > 0:
            o["key"] = f"{o['key']}0"
    if not any(o["role"] == "manipulated" for o in objects):
        raise ValueError(f"[parse] 조작 물체가 없다: {resp}")
    task = {"instruction": instruction, "support_surface": raw.get("support_surface", "table"), "objects": objects}
    dump(out_path, task)
    for o in objects:
        log.info(f"[parse] {o['role']:11s} {o['key']:16s} prompt='{o['sam3_prompt']}'  {o['description']}")
    return task
