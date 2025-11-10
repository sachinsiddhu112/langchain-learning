import streamlit as st
import langchain_helper_for_youtube as lch_for_youtube
import langchain_helper_for_articles as lch_for_article
import textwrap
import os
from dotenv import load_dotenv

app_type = os.getenv("TYPE")
load_dotenv()
if(app_type == 'youtube'):
    st.title("Youtube Assistent")
    with st.sidebar:
        with st.form(key = 'my_form'):
            youtube_url = st.sidebar.text_area(
                label="Enter the Youtube video url",
                max_chars = 100)
            query = st.sidebar.text_area(
                label="Ask me about the video",
                max_chars=100,
                key="query"
            )
            
            submit_button=st.form_submit_button(label='Submit')
            
            
    if query and youtube_url:
        db = lch_for_youtube.create_vector_db_from_youtube_url(youtube_url)
        response = lch_for_youtube.get_response_from_query(db, query)
        st.subheader("Answer:")
        st.text(textwrap.fill(response, width=100))  
        
                  
if(app_type =='article'):
    st.title("Article Reader")
    with st.sidebar:
        with st.form(key = "my_form2"):
            article_url = st.sidebar.text_area(
                label = "Enter the URL",
                max_chars = 200
            )
            query = st.sidebar.text_area(
                label = "Ask your quesion",
                max_chars = 200
            )
            
            submit_button = st.form_submit_button(label = "Submit")
            
    if submit_button and query and article_url:
        db = lch_for_article.create_vector_db_from_article_url(article_url)
        response = lch_for_article.get_response_from_query(db, query)
        st.subheader("Answer:")
        st.text(textwrap.fill(response, width=100))