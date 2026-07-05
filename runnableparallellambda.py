from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel,RunnableLambda


load_dotenv()

short_prompt=ChatPromptTemplate.from_template("Explain {Topic} in short words ")
detailed_prompt=ChatPromptTemplate.from_template("Explain{Topic} in long words")
Topic=""

model=ChatMistralAI(model="mistral-small-2603")

parser=StrOutputParser()


chain=RunnableParallel({
"short":RunnableLambda(lambda x: x['short'])|short_prompt|model|parser,
"detaild":RunnableLambda(lambda x: x['detaild'])|detailed_prompt|model|parser
})
result=chain.invoke({
    "short":{"Topic":"Machine-Learning"},
    "detaild":{"Topic":"Deep-learning"}
    })
print(result['short'])
print(result['detaild'])