Simple AI Chatbot using llama + RAG

Install
pip install flask requests \
langchain langchain-community langchain-text-splitters chromadb \
sentence-transformers transformers numpy && \
pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 \
--index-url https://download.pytorch.org/whl/cu118

Run
python app.py
open http://127.0.0.1:5000/
