from dotenv import load_dotenv
load_dotenv()
from langchain_community.tools.tavily_search import TavilySearchResults
from  langchain_mistralai import ChatMistralAI

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
serac_tools=TavilySearchResults(max_result=5)
llm=ChatMistralAI(model="mistral-small-2603")

prompt=ChatPromptTemplate.from_template("""
you are helpful assistant
summerize the following news into bullet points
{news}
""")
chain=prompt|llm|StrOutputParser()
news_result=serac_tools.run("latest news of cabgemeni company of india ")
result=chain.invoke({"news":news_result})
print(result)

