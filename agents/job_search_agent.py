from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch

from models.agent_response import AgentResponse

llm = ChatGoogleGenerativeAI(
        temperature=0,
        model="gemini-2.5-flash"
    )
tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)