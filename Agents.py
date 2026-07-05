#First step loading all the libraries

from dotenv import load_dotenv
load_dotenv()

import os
import requests
from langchain_mistralai import ChatMistralAI
from langchain.tools import tool 
from langchain_core.messages import HumanMessage,ToolMessage
from tavily import TavilyClient
from langchain.agents import create_agent
from rich import print
from langchain.agents.middleware import wrap_tool_call

# now create some tools
# Tavily client automatically reads TAVILY_API_KEY from .env
client = TavilyClient()

#wheater tool

@tool
def get_wheater(city:str)->str:
    """ Get current weather of city"""
    api_key = os.getenv("OPENWEATHER_API_KEY")
    
    url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric"
    
    response=requests.get(url)
    print(response.status_code)
    print(response.text)
    

    data = response.json()
    if response.status_code != 200:
        return "Unable to fetch weather."

    return (
        f"City: {city}\n"
        f"Temperature: {data['main']['temp']}°C\n"
        f"Weather: {data['weather'][0]['description']}\n"
        f"Humidity: {data['main']['humidity']}%"
    )


# tavily tool
@tool
def get_city_news(city: str) -> str:
    """
    Returns the latest news about a given city.
    Use this tool whenever the user asks for current or latest news.
    """

    response = client.search(
        query=f"Latest news about {city}",
        search_depth='basic',
        max_results=3
    )

    news = []

    for item in response["results"]:
        news.append(
            f"Title: {item['title']}\n"
            f"Content: {item['content']}\n"
            f"Source: {item['url']}"
        )

    return "\n\n".join(news)



llm=ChatMistralAI(model="mistral-small-2603")

# tools={
#     "get_weather":get_wheater,
#     "get_city_news":get_city_news
# }
# llm_with_loop=llm.bind_tools([get_wheater,get_city_news])

#Agent loop very very important
# Wrap all tool calls
@wrap_tool_call
def human_in_loop(request, handler):
    tool_name = request.tool_call["name"]

    if tool_name in ["get_wheater", "get_city_news"]:
        approval = input(
            f"Do you want to allow '{tool_name}'? (yes/no): "
        )

        if approval.lower() != "yes":
            return "Tool execution cancelled by the user."

    return handler(request)

agent = create_agent(
    llm,
    tools=[get_wheater,get_city_news],
    system_prompt="You are a helpful assistant. Be concise and accurate.",
    middleware=[human_in_loop]
)

print("City Agent|type exit for quit")

while True:
    user_input=input("You:")
    if user_input.lower()=="exit":
        break
    result = agent.invoke(
    {"messages": [{"role": "user", "content": user_input}]}
    )
    

    # Final response
    print(result["messages"][-1].content)

     


