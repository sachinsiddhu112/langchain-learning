import os
from dotenv import load_dotenv
from langchain_openai import OpenAI
from langchain_core.prompts import PromptTemplate
load_dotenv()

def get_pet_name(animal_type):
    llm = OpenAI(temperature=0.7)
    prompt_template = PromptTemplate.from_template("Suggest 3 unique and creative names for a {animal_type}.")
    chain = prompt_template | llm
    response = chain.invoke({'animal_type': animal_type})
    print("Raw response from LLM:", response)
    return response.strip().split('\n')

if __name__ == "__main__":
    pet_names = get_pet_name("cow")
    # for idx, name in enumerate(pet_names, start=1):
    #     print(f"{idx}. {name}")
