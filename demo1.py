import os
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# 1. Setup Mock Research Data (Your "External Knowledge")
research_data = [
    "The New-Age Alloy (NAA-2026) has a melting point of 4,500 degrees Celsius.",
    "NAA-2026 was developed by the Alpha Lab specifically for deep-space hull construction.",
    "Unlike standard titanium, NAA-2026 remains ductile at cryogenic temperatures."
]

# 2. Create Vector Store (The 'Retrieval' part)
# Note: Requires OPENAI_API_KEY environment variable
embeddings = OpenAIEmbeddings()
vectorstore = FAISS.from_texts(research_data, embeddings)
retriever = vectorstore.as_retriever()

# 3. Define the Augmented Prompt
template = """Answer the question based only on the following context:
{context}

Question: {question}
"""
prompt = ChatPromptTemplate.from_template(template)
model = ChatOpenAI(model="gpt-4o")

# 4. The RAG Chain
rag_chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | model
    | StrOutputParser()
)

# 5. Demonstration
question = "What is the specific melting point of the NAA-2026 alloy?"
response = rag_chain.invoke(question)

print(f"User Question: {question}")
print(f"RAG Response: {response}")