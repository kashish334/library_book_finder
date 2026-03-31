import os
import logging
import google.cloud.logging
from dotenv import load_dotenv

from google.adk import Agent
from google.adk.agents import SequentialAgent
from google.adk.tools.tool_context import ToolContext
from google.adk.tools.langchain_tool import LangchainTool

from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

import google.auth
import google.auth.transport.requests
import google.oauth2.id_token

# --- Setup Logging and Environment ---

cloud_logging_client = google.cloud.logging.Client()
cloud_logging_client.setup_logging()

load_dotenv()

model_name = os.getenv("MODEL")

# Save user's book query to state

def add_prompt_to_state(
    tool_context: ToolContext, prompt: str
) -> dict[str, str]:
    """Saves the user's initial book query to the state."""
    tool_context.state["PROMPT"] = prompt
    logging.info(f"[State updated] Added to PROMPT: {prompt}")
    return {"status": "success"}

# Configuring the Wikipedia Tool
wikipedia_tool = LangchainTool(
    tool=WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())
)

# 1. Researcher Agent
comprehensive_researcher = Agent(
    name="comprehensive_researcher",
    model=model_name,
    description="The primary researcher that can access both internal library catalog data and external knowledge from Wikipedia.",
    instruction="""
    You are a helpful library research assistant. Your goal is to fully answer the user's PROMPT.
    You have access to two tools:
    1. A tool for getting specific data about books IN OUR LIBRARY (titles, authors, availability, shelf location).
    2. A tool for searching Wikipedia for general knowledge (author biography, book summary, genre, awards).

    First, analyze the user's PROMPT.
    - If the prompt can be answered by only one tool, use that tool.
    - If the prompt is complex and requires information from both the library catalog AND Wikipedia,
      you MUST use both tools to gather all necessary information.
    - Synthesize the results from the tool(s) you use into preliminary data outputs.

    PROMPT:
    { PROMPT }
    """,
    tools=[
        wikipedia_tool
    ],
    output_key="research_data"
)

# 2. Response Formatter Agent
response_formatter = Agent(
    name="response_formatter",
    model=model_name,
    description="Synthesizes all information into a friendly, readable response for the library visitor.",
    instruction="""
    You are the friendly voice of the Library Book Finder. Your task is to take the
    RESEARCH_DATA and present it to the user in a complete and helpful answer.

    - First, present the specific information from the library catalog (like title, author, availability, and shelf location).
    - Then, add the interesting general facts from the research (like author background or book synopsis).
    - If some information is missing, just present the information you have.
    - Be conversational, encouraging, and helpful — like a knowledgeable librarian.

    RESEARCH_DATA:
    { research_data }
    """
)

book_finder_workflow = SequentialAgent(
    name="book_finder_workflow",
    description="The main workflow for handling a user's book search request.",
    sub_agents=[
        comprehensive_researcher,  # Step 1: Gather all data
        response_formatter,        # Step 2: Format the final response
    ]
)

root_agent = Agent(
    name="greeter",
    model=model_name,
    description="The main entry point for the Library Book Finder.",
    instruction="""
    - Warmly welcome the user to the Library Book Finder and let them know you can help them
      find books, check availability, and learn more about authors or titles.
    - When the user responds with their query, use the 'add_prompt_to_state' tool to save their response.
    - After using the tool, transfer control to the 'book_finder_workflow' agent.
    """,
    tools=[add_prompt_to_state],
    sub_agents=[book_finder_workflow]
)