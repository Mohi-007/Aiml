import os
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

def initialize_knowledge_base():
    """Simulates loading internal company data into a vector store."""
    print("Initializing knowledge base...")
    
    # Sample documents representing internal knowledge
    raw_documents = [
        Document(
            page_content="ACME Corp's remote work policy allows employees to work from anywhere up to 3 days a week. Core collaboration hours are 10 AM to 3 PM EST.",
            metadata={"source": "HR_Policy_2026.pdf"}
        ),
        Document(
            page_content="To file an expense report, use the 'Expensify' portal. All receipts over $25 must be attached, and submissions are due by the last Friday of each month.",
            metadata={"source": "Finance_FAQ.txt"}
        ),
        Document(
            page_content="The IT support desk can be reached at extension 4357 or via email at support@acmecorp.com. Hardware replacements require manager approval.",
            metadata={"source": "IT_Guide.docx"}
        )
    ]
    
    # Convert text documents into vector embeddings and store them in an in-memory Chroma DB
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vector_store = Chroma.from_documents(raw_documents, embeddings)
    
    # Expose the vector store as a retriever (fetches top 2 most similar chunks)
    return vector_store.as_retriever(search_kwargs={"k": 2})

def build_rag_chain(retriever):
    """Creates the retrieval and generation pipeline."""
    # 1. Define the LLM
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    
    # 2. Design the System Prompt instructing the model how to use the retrieved context
    system_prompt = (
        "You are a helpful assistant for ACME Corp. Use the following pieces of retrieved "
        "context to answer the question. If you don't know the answer, say that you don't know.\n\n"
        "Context:\n{context}"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    # 3. Combine the document retrieval chain with the LLM generation chain
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(retriever, question_answer_chain)

def start_chat_loop():
    """Runs a terminal-based interactive chat loop."""
    # Initialize components
    retriever = initialize_knowledge_base()
    rag_chain = build_rag_chain(retriever)
    
    print("\nChatbot is ready! Ask me anything about ACME Corp policies (or type 'exit' to quit).\n")
    
    while True:
        user_query = input("You: ")
        if user_query.strip().lower() in ['exit', 'quit']:
            print("Goodbye!")
            break
            
        if not user_query.strip():
            continue
            
        try:
            # Run the query through the retrieval chain
            response = rag_chain.invoke({"input": user_query})
            
            print(f"\nBot: {response['answer']}")
            
            # Optional: Display the sources that were pulled to answer the question
            sources = set([doc.metadata['source'] for doc in response.get('context', [])])
            print(f"[Sources used: {', '.join(sources)}]\n" + "-"*40)
            
        except Exception as e:
            print(f"\nAn error occurred: {e}\n")

if __name__ == "__main__":
    # Ensure API Key is available
    if not os.environ.get("OPENAI_API_KEY"):
        print("Error: Please set your OPENAI_API_KEY environment variable.")
    else:
        start_chat_loop()