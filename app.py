#fast api -python based web framework
#application programming interface
#uvicorn-> light weight web server
from fastapi import FastAPI,Requests
from pydantic import BaseModel #python module used to validate requests
from transformers import T5ForConditionalGeneration ,T5Tokenizer
import torch
import re
from fastapi.templating import Jinja2Templates #UI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

#initialise our fastapi app
app=FastAPI(title="Text Summarizer App",description="Text Summarization using T5",version="1.0")

#model & tokenizer
model=T5ForConditionalGeneration.from_pretrained("./saved_summary_model")
tokenizer=T5Tokenizer.from_pretrained("./saved_summary_model")

#templating
templates=Jinja2Templates(directory=".")

#input schema/format for dialogue=> string
class DialogueInput(BaseModel):
    dialogue: str
#regular expressions
def clean_data(text):
    text=re.sub(r"\r\n"," ",text)#lines (substitute fun)
    text=re.sub(r"\s+"," ",text)#spaces
    text=re.sub(r"<.*?>"," ",text)#html tags <p> <h1>
    text=text.strip().lower()#strip-> extra space remove
    return text

#Test the core logic for summarization
def summarize_dialogue(dialogue:str):
  dialogue=clean_data(dialogue)#clean
  #tokenize
  inputs=tokenizer(
      dialogue,
      padding="max_length",
      truncation=True,
      return_tensors="pt"#pytorch tensors

  )
  #generate summary in form of tokens (ids)
  targets=model.generate(
      input_ids=inputs["input_ids"],
      attention_mask=inputs["attention_mask"],
      max_length=150,num_beams=4,#compare 4 diff summary sequences
      early_stopping=True#stop at eos 
  )
  #token ids to text summary n decode
  summary=tokenizer.decode(targets[0],skip_special_tokens=True)#eos sep
  return summary

#API Endpoints
@app.post("/summarize/")
async def summarize(dialogue_input: DialogueInput):
    summary = summarize_dialogue(dialogue_input.dialogue)
    return {"summary": summary}

@app.get("/", response_class=HTMLResponse)
async def home(request: Requests):
    return templates.TemplateResponse("index.html", {"request": request})

