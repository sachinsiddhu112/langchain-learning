import os
from dotenv import load_dotenv
from langchain_openai import OpenAI

load_dotenv()

def get_pet_name():
    llm = OpenAI(temperature=0.7)
    prompt = "Suggest 3 unique and creative names for a pet."
    response = llm.invoke(prompt)
    return response.strip().split('\n')

if __name__ == "__main__":
    pet_names = get_pet_name()
    for idx, name in enumerate(pet_names, start=1):
        print(f"{idx}. {name}")
