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
    documents = [
    "HSBC and Mistral AI announce a strategic partnership to accelerate generative AI adoption across the global bank",
    "Partnership announcement date: 01 December 2025",
    "Partnership nature: Multi-year collaboration with access to Mistral AI’s commercial models (including future developments)",
    "Collaboration focus: Joint development of generative AI solutions by HSBC and Mistral’s applied AI, science, and engineering teams",
    "Core collaboration approach: Combine HSBC’s internal technology capabilities with Mistral AI’s expertise in foundational model development",
    "Key deployment method: Self-hosted AI models operating on HSBC’s internal technology systems",
    "HSBC’s AI strategy context: Continually assesses a wide range of large language models (LLMs) as part of its technology strategy",
    "Immediate AI application areas for internal tools:",
    "  - Business task support: Enables client-facing teams to deliver tailored communications quickly, marketing teams to launch hyper-personalised campaigns, and procurement teams to identify risks and savings opportunities",
    "  - Financial analysis enhancement: Improves analysis of complex, document-heavy client lending or financing processes",
    "  - Multilingual services: Provides translation and validation of information in multiple languages to support customer interactions",
    "  - Faster innovation cycles: Helps teams prototype, validate, and launch new processes/features more rapidly",
    "Long-term focus areas (future customer-facing innovations):",
    "  - Improvements to credit and lending processes",
    "  - Enhancement of customer onboarding",
    "  - Strengthened fraud and anti-money laundering checks",
    "Partnership core goals: Increase business efficiencies, save employees time, and better serve millions of global customers",
    "Shared commitment: Responsible use of AI, adhering to highest standards of AI transparency, data privacy, and technology development",
    "Quotes from key leaders:",
    "  - Georges Elhedery (Group CEO, HSBC): The partnership advances HSBC’s technology strategy, equips colleagues with innovative tools to simplify tasks and focus on customer delivery",
    "  - Arthur Mensch (Co-Founder & CEO, Mistral AI): Proud of the long-term partnership; Mistral’s customisable enterprise-grade AI solutions will reinvent HSBC’s workflows/services with full data ownership, delivering AI-powered tools for employees and new banking services for global customers",
    "HSBC key details:",
    "  - Parent company: HSBC Holdings plc",
    "  - Headquarters: London",
    "  - Global presence: Offices in 57 countries and territories",
    "  - Assets as of 30 September 2025: US$3,234bn",
    "  - Status: One of the world’s largest banking and financial services organisations",
    "Mistral AI key details:",
    "  - Core focus: Pioneer in generative artificial intelligence",
    "  - Mission: Democratise AI through high-performance, optimised, cutting-edge open-source models, products, solutions, and end-to-end infrastructure (Mistral Compute)",
    "  - Headquarters: France",
    "  - Organizational trait: Independent",
    "  - Technology approach: Decentralised and transparent",
    "  - Global presence: Strong footprint in the United States, United Kingdom, and Singapore"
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