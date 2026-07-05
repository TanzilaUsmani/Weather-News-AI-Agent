from dotenv import load_dotenv
load_dotenv()
from langchain_mistralai import ChatMistralAI
from langchain.tools import tool
from rich import print
from langchain_core.messages import HumanMessage



# step 1 craeting a tool
@tool
def get_length(text=str)->int:
     """ You are a length generator tool so give me legth of text """
     return len(text)

llm=ChatMistralAI(model="mistral-small-2603")

#step 2 tool binding
message=[]
llm_with_tool=llm.bind_tools([get_length])
query=HumanMessage("Retuen the number of characters in the given text:'Hello how are you'")
message.append(query)
result=llm_with_tool.invoke(message)
message.append(result)
print(message)

    