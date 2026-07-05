from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel,RunnablePassthrough


load_dotenv()

model=ChatMistralAI(model="mistral-small-2603")

parser=StrOutputParser()
code_prompt=ChatPromptTemplate.from_messages([
    ("system","You are code generator"),
    ("human","{topic}")
])
explain_prompt=ChatPromptTemplate.from_messages([
    ("system","You are helpful assistant who explain the codes"),
    ("human","Explain the following code in simple words {code}")
])

seq=code_prompt|model|parser|explain_prompt|model|parser

seq2=RunnableParallel({
    "code":RunnablePassthrough(),
    "explanation":explain_prompt|model|parser
})

chain=seq|seq2
result=chain.invoke({"topic":"Please write code of palindrome in javascript"})
print(result['code'])
print(result['explanation'])
