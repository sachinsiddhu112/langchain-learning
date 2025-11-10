# Load a YouTube video and convert its transcript into documents
from langchain_community.document_loaders import YoutubeLoader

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
def create_vector_db_from_youtube_url(video_url: str) -> FAISS:
    # Load the YouTube video transcript
    loader  = YoutubeLoader.from_youtube_url(video_url)
    transcript = loader.load()
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size = 1000, chunk_overlap = 100)
    docs = text_splitter.split_documents(transcript)
    
    db = FAISS.from_documents(docs, embeddings)
    return db


def get_response_from_query(db, query, k=5):
    
    docs = db.similarity_search(query, k=k)
    docs_page_content = " ".join([d.page_content for d in docs])
    
    llm = OpenAI(model = "gpt-4o-mini")
    from langchain_core.prompts import PromptTemplate

    prompt = PromptTemplate(
        input_variables=["question", "docs"],
        template="""
        You are a helpful YouTube assistant that can answer questions about videos based on the video's transcript.

        Answer the following question: {question}

        By searching the following video transcript: {docs}

        Only use the factual information from the transcript to answer the question.

        If you feel like you don't have enough information to answer the question, say "I don't know".

        Your answers should be detailed.
        """
    )
    
    chain = prompt | llm
    response = chain.invoke({"question": query, "docs": docs_page_content})
    response = response.replace("\n", " ")
    return response





    
    