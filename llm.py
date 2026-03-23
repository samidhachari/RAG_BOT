
# llm.py LLM + Prompt


import os
from config import *
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.llms import HuggingFaceHub

def get_llm():

    if LLM_PROVIDER == "mistral":
        return ChatMistralAI(
            model=LLM_MODEL,
            api_key=os.getenv("MISTRAL_API_KEY")
        )

    elif LLM_PROVIDER == "huggingface":
        return HuggingFaceHub(
            repo_id="mistralai/Mistral-7B-Instruct-v0.1",
            huggingfacehub_api_token=os.getenv("HF_TOKEN"),
            model_kwargs={"temperature": 0.7, "max_new_tokens": 512}
        )

def get_prompt():
    return ChatPromptTemplate.from_messages([
            ("system", """
    You are a helpful AI assistant.

    Rules:
    1. Answer ONLY from given context
    2. If answer not found → say "Not Found"
    3. Be concise
    4. Cite chunk_id when possible
    """),
            ("human", """
    Context: {context}
    Question: {question}
    """)
        ])