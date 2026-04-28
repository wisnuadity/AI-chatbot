# libraries
import random
import numpy as np
import pickle
import json
from flask import Flask, render_template, request, jsonify
from flask_ngrok import run_with_ngrok
import nltk
#from keras.models import load_model
from nltk.stem import WordNetLemmatizer
lemmatizer = WordNetLemmatizer()
from ollama import chat
import requests
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
loader = TextLoader("knowledge.txt", encoding="utf-8")
documents = loader.load()
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = splitter.split_documents(documents)

embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = Chroma.from_documents(
    documents=chunks,
    embedding=embedding,
    persist_directory="vector_db"
)

db.persist()

print("Vector database created.")


app = Flask(__name__)
# run_with_ngrok(app) 

@app.route("/")
def home():
    return render_template("index.html")

OLLAMA_URL = "http://localhost:11434/api/generate"
@app.route("/get", methods=["POST"])
def chatbot_response():
    msg = request.form["msg"]

    docs = db.similarity_search(msg, k=3)

    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""
        You are an AI assistant. Answer the question using the context below.
        If the answer is not in the context, say you don't know.

        Context:
        {context}

        Question:
        {msg}

        Answer:
        """

    payload = {
        "model": "llama3.2",
        "prompt": prompt,
        "stream": False
    }

    res = requests.post(OLLAMA_URL, json=payload)
    data = res.json()

    return data.get("response", "")


def chatbot_response_ollama():
    msg = request.form["msg"]
    payload = {
        "model": "llama3.2",
        "prompt": msg,
        "stream": False
    }

    res = requests.post(OLLAMA_URL, json=payload)
    data = res.json()

    return data.get("response", "")
    #return res.text



if __name__ == "__main__":
    app.run()

