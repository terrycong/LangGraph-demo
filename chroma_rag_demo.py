"""
Chroma RAG Demo with Ollama and LangChain

This script demonstrates a Retrieval-Augmented Generation (RAG) system using:
- Chroma as the vector database
- Ollama as the local LLM
- LangChain for orchestration
"""

import os
import sys
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import tempfile

def create_sample_documents():
    """Create sample documents to demonstrate the RAG system."""
    documents =  [
    "Mia, a part-time baker in a coastal town, had run her small bakery for five quiet years.",
    "Her shop, ‘Seaside Crust,’ was loved by locals for its buttery croissants and lemon tarts.",
    "The trouble began when a large chain bakery opened across the street, offering lower prices.",
    "Within weeks, Mia’s regular customers started drifting away, and her sales dropped sharply.",
    "She stayed up late each night, worrying she’d have to close the shop she’d worked so hard for.",
    "One morning, Mia noticed tourists struggling to find fresh, local snacks for beach picnics.",
    "Instead of competing on price, she decided to create a ‘Beach Picnic Box’ unique to her bakery.",
    "The boxes included her signature pastries, local honey, and gluten-free options for travelers.",
    "She hand-delivered samples to nearby hotels and put up colorful signs by the town’s boardwalk.",
    "At first, only a few tourists tried the boxes—but word spread fast about their fresh, local taste.",
    "A travel blogger visited the shop and featured the picnic boxes in a viral coastal travel post.",
    "Soon, Mia’s bakery was busier than ever, with tourists and locals lining up for the picnic boxes.",
    "The chain bakery, lacking unique local offerings, failed to attract the same loyal crowd.",
    "Mia learned that success wasn’t about matching competitors, but leaning into what made her shop special.",
    "Years later, ‘Seaside Crust’ remained a staple of the town, known for its beloved picnic boxes."
]
    
    # Create a temporary text file with the sample documents
    temp_file = tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt', encoding='utf-8')
    temp_file.write("\n".join(documents))
    temp_file.close()
    
    return temp_file.name

def main():
    print("Starting Chroma RAG Demo with Ollama and LangChain...")
    print("Make sure Ollama is running with the required models (qwen3:8b, nomic-embed-text)...")
    
    try:
        # Load sample documents
        doc_path = create_sample_documents()
        loader = TextLoader(doc_path, encoding='utf-8')
        documents = loader.load()
        
        # Split documents into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        texts = text_splitter.split_documents(documents)
        
        print(f"Loaded and split {len(texts)} document chunks")
        
        # Initialize Ollama embeddings
        print("Initializing embeddings with Ollama...")
        embeddings = OllamaEmbeddings(
            model="nomic-embed-text",  # This is a common embedding model for Ollama
            base_url="http://localhost:11434"
        )
        
        # Create Chroma vector store
        print("Creating Chroma vector store...")
        vectorstore = Chroma.from_documents(
            texts, 
            embeddings,
            collection_name="rag_demo"
        )
        
        print("Vector store created successfully")
        
        # Initialize Ollama LLM using the new ChatOllama class
        print("Initializing Ollama LLM...")
        llm = ChatOllama(
            model="qwen3:8b",  # Using the same model as in lgdemo.py
            base_url="http://localhost:11434",
            temperature=0.2
        )
        
        # Create a retriever
        retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 3}  # Retrieve top 3 similar documents
        )
        
        # Create a QA prompt template
        template = """Use the following pieces of context to answer the question at the end. 
        If you don't know the answer, just say that you don't know, don't try to make up an answer.
        Use three sentences maximum and keep the answer as concise as possible.
        Always say "thanks for asking!" at the end of the answer.
        
        {context}
        
        Question: {question}
        Helpful Answer:"""
        
        QA_CHAIN_PROMPT = PromptTemplate(input_variables=["context", "question"], template=template)
        
        # Create the RAG chain
        rag_chain = QA_CHAIN_PROMPT | llm | StrOutputParser()
        
        print("\nRAG system is ready! You can now ask questions.")
        print("Try asking questions related to LangChain, Chroma, Ollama, or RAG.")
        print("Type 'quit' to exit.\n")
        
        # Interactive loop
        while True:
            query = input("Enter your question: ")
            if query.lower() in ['quit', 'exit', 'q']:
                break
                
            try:
                # Get relevant documents using the retriever directly
                relevant_docs = retriever.invoke(query)
                
                # Format context from relevant documents
                context = "\n\n".join(doc.page_content for doc in relevant_docs)
                
                # Create the input for the chain
                chain_input = {
                    "context": context,
                    "question": query
                }
                
                # Run the chain
                result = rag_chain.invoke(chain_input)
                
                print(f"Answer: {result}")
                
                # Show source documents
                print(f"Source documents: {len(relevant_docs)}")
                for i, doc in enumerate(relevant_docs):
                    print(f"  Source {i+1}: {doc.page_content[:100]}...")
                print()
            except Exception as e:
                print(f"Error processing query: {e}")
                print("Make sure Ollama is running and the required models are available.\n")
        
        # Clean up temporary file
        os.unlink(doc_path)
        
        print("Demo completed!")
        
    except Exception as e:
        print(f"Error during execution: {e}")
        print("Make sure you have installed the required packages and Ollama is running.")
        sys.exit(1)

if __name__ == "__main__":
    main()