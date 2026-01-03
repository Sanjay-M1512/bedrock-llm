from fastapi import FastAPI
from pydantic import BaseModel
from bedrock_client import generate_text

app = FastAPI(title="Bedrock LLM API")

class ChatRequest(BaseModel):
    prompt: str
    max_tokens: int = 200

@app.get("/")
def health():
    return {"status": "Bedrock LLM running"}

@app.post("/chat")
def chat(req: ChatRequest):
    return {
        "prompt": req.prompt,
        "response": generate_text(req.prompt, req.max_tokens)
    }
