import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from langchain_huggingface import HuggingFaceEndpoint, HuggingFaceEndpointEmbeddings, ChatHuggingFace
from cancer_rag.config import HF_TOKEN, EMBEDDING_MODEL, LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS
from cancer_rag.rag_core import answer_with_rag

llm = HuggingFaceEndpoint(repo_id=LLM_MODEL, provider="featherless-ai", temperature=LLM_TEMPERATURE,
                          max_new_tokens=LLM_MAX_TOKENS, huggingfacehub_api_token=HF_TOKEN)
chat_model = ChatHuggingFace(llm=llm, temperature=LLM_TEMPERATURE)
embeddings = HuggingFaceEndpointEmbeddings(repo_id=EMBEDDING_MODEL, huggingfacehub_api_token=HF_TOKEN)

question = "¿Qué complicaciones pueden aparecer si no se controlan adecuadamente las náuseas y vómitos en pacientes con quimioterapia?"
answer, docs = answer_with_rag(question, chat_model, embeddings)
print("\nRESPUESTA:\n", answer)