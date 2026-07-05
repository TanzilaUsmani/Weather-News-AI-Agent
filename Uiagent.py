import streamlit as st
from dotenv import load_dotenv
load_dotenv()

import os
import requests
from langchain_mistralai import ChatMistralAI
from langchain.tools import tool
from tavily import TavilyClient
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call

# ------------------ Tools ------------------

client = TavilyClient()

@tool
def get_wheater(city: str) -> str:
    """Get current weather of city"""

    api_key = os.getenv("OPENWEATHER_API_KEY")

    url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric"

    response = requests.get(url)
    data = response.json()

    if response.status_code != 200:
        return "Unable to fetch weather."

    return (
        f"City: {city}\n"
        f"Temperature: {data['main']['temp']}°C\n"
        f"Weather: {data['weather'][0]['description']}\n"
        f"Humidity: {data['main']['humidity']}%"
    )


@tool
def get_city_news(city: str) -> str:
    """Returns latest news about a city."""

    response = client.search(
        query=f"Latest news about {city}",
        search_depth="basic",
        max_results=3,
    )

    news = []

    for item in response["results"]:
        news.append(
            f"Title: {item['title']}\n"
            f"Content: {item['content']}\n"
            f"Source: {item['url']}"
        )

    return "\n\n".join(news)


llm = ChatMistralAI(model="mistral-small-2603")


@wrap_tool_call
def human_in_loop(request, handler):
    tool_name = request.tool_call["name"]

    if tool_name in ["get_wheater", "get_city_news"]:
        approval = st.radio(
            f"Allow tool '{tool_name}'?",
            ["Yes", "No"],
            key=tool_name
        )

        if st.button("Submit", key=f"btn_{tool_name}"):

            if approval == "No":
                return "Tool execution cancelled by the user."

            return handler(request)

        st.stop()

    return handler(request)


agent = create_agent(
    llm,
    tools=[get_wheater, get_city_news],
    middleware=[human_in_loop],
    system_prompt="You are a helpful assistant. Be concise and accurate."
)

# ------------------ Streamlit UI ------------------

st.set_page_config(page_title="City Agent", page_icon="🌍")

st.title("🌍 City Agent")

query = st.text_input("Ask something")

if st.button("Send"):

    result = agent.invoke(
        {"messages": [{"role": "user", "content": query}]}
    )

    st.write(result["messages"][-1].content)