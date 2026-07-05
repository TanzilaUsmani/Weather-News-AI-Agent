from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


load_dotenv()

prompt=ChatPromptTemplate.from_template("Explain {Topic} in simple words ")

model=ChatMistralAI(model="mistral-small-2603")

parser=StrOutputParser()

chain=prompt|model|parser
result=chain.invoke("gove me list of country who quilify for knock out in fifa 2026 world cup")
print(result)