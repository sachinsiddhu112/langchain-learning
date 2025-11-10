# Load a YouTube video and convert its transcript into documents
from langchain_community.document_loaders import WebBaseLoader

# Used to split large chunks of text (like transcripts) into smaller, overlapping chunks
# for better embedding and retrieval performance
from langchain_text_splitters import RecursiveCharacterTextSplitter

# FAISS (Facebook AI Similarity Search) is a library for efficient similarity search
# and clustering of dense vectors — used here as the vector database
from langchain_community.vectorstores import FAISS

# OpenAI model wrapper for text generation (e.g., GPT models)
# Provides embedding generation using OpenAI's embedding models (e.g., `text-embedding-3-small`)
from langchain_openai import OpenAI, OpenAIEmbeddings

# Used to create templates for structured prompts to send to LLMs
from langchain_core.prompts import PromptTemplate

# Loads environment variables from a .env file (like API keys)
from dotenv import load_dotenv




load_dotenv()

embeddings = OpenAIEmbeddings()

video_url = "https://www.youtube.com/watch?v=1bUy-1hGZpI"
def create_vector_db_from_article_url(video_url: str) -> FAISS:
    # Load the YouTube video transcript
    loader  = WebBaseLoader(video_url)
    article = loader.load()
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size = 1000, chunk_overlap = 100)
    docs = text_splitter.split_documents(article)
    
    db = FAISS.from_documents(docs, embeddings)
    return db


def get_response_from_query(db, query, k=5):
    
    docs = db.similarity_search(query, k=k)
    docs_page_content = " ".join([d.page_content for d in docs])
    
    llm = OpenAI(model = "gpt-4o-mini")

    prompt = PromptTemplate(
        input_variables=["question", "docs"],
        template = """
            You are a helpful article assistant that answers questions based only on the article text provided.

            Instructions:
            - Use only factual information from the text.
            - If the answer cannot be found, say "I don't know."
            - Provide a detailed and well-structured response.

            Article Text:
            {docs}

            Question:
            {question}

            Answer:
            """

    )
    
    chain = prompt | llm
    response = chain.invoke({"question": query, "docs": docs_page_content})
    response = response.replace("\n", " ")
    print(response)
    return response





    
    