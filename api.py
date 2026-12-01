import os
import requests
from bs4 import BeautifulSoup
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from google import genai
from google.genai import types

app = FastAPI()

# Allows any client website to talk to your API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Store scraped website text in memory
SITE_DATA = {"content": "We are a helpful business. Ask us anything!"}

class TrainRequest(BaseModel):
    url: str

class ChatRequest(BaseModel):
    message: str

@app.get("/")
def home():
    return {"status": "AI Support API is running!"}

@app.post("/train")
def train_bot(req: TrainRequest):
    headers = {"User-Agent": "Mozilla/5.0"}
    res = requests.get(req.url, headers=headers, timeout=10)
    soup = BeautifulSoup(res.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer"]):
        tag.decompose()
    SITE_DATA["content"] = " ".join(soup.stripped_strings)[:25000]
    return {"status": "trained", "url": req.url}

@app.post("/chat")
def chat_with_bot(req: ChatRequest):
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return {"reply": "Server error: API key not configured."}

    system_rules = f"""
    You are a polite customer support assistant for the business below.
    Answer ONLY using the Website Content provided. Keep replies under 3 sentences.
    If unsure, say: "Let me connect you with a human team member—please leave your email!"

    Website Content:
    {SITE_DATA['content']}
    """

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=req.message,
        config=types.GenerateContentConfig(
            system_instruction=system_rules,
            temperature=0.2,
        ),
    )
    return {"reply": response.text}
