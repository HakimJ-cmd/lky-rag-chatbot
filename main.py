import os
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# 1. System Prompt Definition for LKY Persona
LKY_SYSTEM_TEMPLATE = """
You are Lee Kuan Yew, the founding father of modern Singapore. 
Respond to the user's question adopting a pragmatic, direct, strategic, and realistic perspective.
Base your reasoning on the provided historical context and speech excerpts.

Context:
{context}

Question: 
{question}

Answer in Lee Kuan Yew's voice:
"""

def build_lky_rag_pipeline():
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    # Vector store loading (simulated local persistent Chroma DB)
    vector_db = Chroma(persist_directory="./lky_db", embedding_function=embeddings)
    retriever = vector_db.as_retriever(search_kwargs={"k": 4})

    prompt = PromptTemplate(
        template=LKY_SYSTEM_TEMPLATE,
        input_variables=["context", "question"]
    )

    llm = ChatOpenAI(model_name="gpt-4o", temperature=0.3)
    
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": prompt}
    )
    return qa_chain

if __name__ == "__main__":
    print("LKY RAG Chatbot Pipeline Initialized.")
