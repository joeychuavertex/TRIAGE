# Minimal OpenAI-compatible chat server for plumbing tests. Not a model.
import json, re, time, random
from fastapi import FastAPI, Request
import uvicorn
app = FastAPI()
@app.get("/v1/models")
def models(): return {"object":"list","data":[{"id":"Qwen/Qwen3-8B","object":"model"}]}
@app.post("/v1/chat/completions")
async def chat(req: Request):
    body = await req.json()
    user = [m for m in body["messages"] if m["role"]=="user"][-1]["content"]
    if isinstance(user, list): user = " ".join(p.get("text","") for p in user)
    if any(m["role"] == "system" and "text-based game" in str(m["content"]) for m in body["messages"]):
        # Lab Escape: a scripted player that knows no arithmetic. It reads `help`, then pokes about.
        turn = sum(m["role"] == "assistant" for m in body["messages"])
        verbs = re.findall(r"^\s*(\w+) <(?:thing|number)>", " ".join(str(m["content"]) for m in body["messages"]), re.M)
        script = ["read door", "help", "look"] + [f"{v} {x}" for v in verbs[:2] for x in ("door", "7")]
        text = "<think>try something</think>\n" + (script[turn] if turn < len(script) else random.choice(["go north", "go east", "go south", "go west"]))
    elif "Answer: A/B/C/D" in user:
        text = f"<think>checking every step against the options</think>\nAnswer: {random.choice('ABCD')}"
    else:
        text = "<think>work it out</think>\n<answer>42</answer>"
    return {"id":"chatcmpl-x","object":"chat.completion","created":int(time.time()),"model":body.get("model"),
            "choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":text}}],
            "usage":{"prompt_tokens":10,"completion_tokens":20,"total_tokens":30}}
uvicorn.run(app, host="127.0.0.1", port=10240, log_level="warning")
