"""Local FastAPI server. No customer account integrations or persistent chat logs."""
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, StrictStr
from chatbot import Chatbot, ROOT

app=FastAPI(title='ShopAssist educational chatbot',version='1.0')
bot=Chatbot()

class ChatRequest(BaseModel):
    message: StrictStr
    previous_intent: StrictStr | None = None

@app.get('/')
def home():
    return FileResponse(ROOT/'static/index.html')

@app.get('/health')
def health():
    return {'status':'ok','intents':len(bot.bundle['responses'])}

@app.post('/api/chat')
def chat(body: ChatRequest):
    try:
        return bot.reply(body.message,body.previous_intent)
    except ValueError as exc:
        raise HTTPException(status_code=400,detail=str(exc)) from exc

if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=8000)
