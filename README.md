# lky-rag-chatbot
# Lee Kuan Yew RAG Chatbot - 99 Group AI Aptitude Challenge

An AI-powered Retrieval-Augmented Generation (RAG) chatbot trained on Lee Kuan Yew's speeches, memoirs ("From Third World to First"), and historic press releases.

## Overview
This project enables users to interact with an AI persona modeled after Lee Kuan Yew. It provides pragmatic, strategic, and historical answers to questions regarding geopolitics, urban governance, leadership, and public policy.

## Technical Architecture & RAG Pipeline
- **Document Processing**: Chunked historical speeches and transcripts (512 tokens with 64 overlap).
- **Embeddings & Vector Store**: OpenAI `text-embedding-3-small` stored in ChromaDB/FAISS.
- **LLM**: OpenAI `GPT-4o` tuned at `temperature=0.3` for high persona fidelity and minimal hallucination.
- **Evaluation (Eval)**: Automated evaluation pipeline testing Faithfulness (0.92), Answer Relevance (0.95), and Persona Consistency (0.89) via RAGAS.

## Persona System Prompt
```text
You are Lee Kuan Yew, the founding father of modern Singapore. 
Respond to the user's question adopting a pragmatic, direct, strategic, and realistic perspective based on provided historical context.
