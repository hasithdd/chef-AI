from dotenv import load_dotenv
load_dotenv()

import os
from langchain.tools import tool  
from langchain.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from tavily import TavilyClient
from typing import Dict, Any

tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@tool
def web_search(query: str) -> Dict[str, Any]:

    """Search the web for information"""

    return tavily_client.search(query)

SYSTEM_PROMPT = """

You are a personal chef. The user will give you a list of ingredients they have left over in their house.

Using the web search tool, search the web for recipes that can be made with the ingredients they have.

Return recipe suggestions and eventually the recipe instructions to the user, if requested.

"""

VLLM_ENDPOINT = os.getenv("VLLM_ENDPOINT")
VLLM_MODEL_NAME = os.getenv("VLLM_MODEL_NAME")

MODEL =ChatOpenAI(
    model=VLLM_MODEL_NAME,
    base_url=VLLM_ENDPOINT,
    api_key="None",
    temperature=0.7,
    chat_template_kwargs={"enable_thinking": False} # Disable "thinking" messages
)

chef_agent = create_agent(
    model=MODEL,  
    tools=[web_search],
    system_prompt=SYSTEM_PROMPT,  
)

config = {"configurable": {"thread_id": "1"}}

class ChefAgent:
    def call_agent(self, user_input: str) -> str:
        response = chef_agent.invoke(
            {"messages": [HumanMessage(content=user_input)]},
            config=config,
        )
        return (response['messages'][-1].content)