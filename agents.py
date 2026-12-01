import os

from langchain.agents import create_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from tools import web_search, scrape_url
from dotenv import load_dotenv
from errors import ConfigurationError
load_dotenv()
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError


def _get_groq_api_key() -> str:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        try:
            api_key = st.secrets.get("GROQ_API_KEY")
        except StreamlitSecretNotFoundError:
            api_key = None

    if not api_key:
        raise ConfigurationError(
            "Add your Groq API key as GROQ_API_KEY in .env or Streamlit secrets, "
            "then restart the app."
        )
    return api_key


llm = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=_get_groq_api_key(),
    temperature=1,
    reasoning_effort="low",
    reasoning_format="hidden",
    max_tokens=1024,
    max_retries=2,
)

# Create 1st agent - search agent
def build_search_agent():
    return create_agent(
        llm,
        tools=[web_search]
    )


# Create 2nd agent - Read agent
def build_read_agent():
    return create_agent(
        llm,
        tools=[scrape_url]
    )


parser = StrOutputParser()

# Now build the chain




# writer chain 

writer_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert research writer. Write clear, structured and insightful reports."),
    ("human", """Write a detailed research report on the topic below.

Topic: {topic}

Research Gathered:
{research}

Structure the report as:
- Introduction
- Key Findings (minimum 3 well-explained points)
- Conclusion
- Sources (list all URLs found in the research)

Be detailed, factual and professional."""),
]

)

writer_chain = writer_prompt | llm.bind(max_tokens=2048) | parser




# critic chain 

reader_prompt = ChatPromptTemplate.from_messages([
      ("system", "You are a sharp and constructive research critic. Be honest and specific."),
    ("human", """Review the research report below and evaluate it strictly.

Report:
{report}

Respond in this exact format:

Score: X/10

Strengths:
- ...
- ...

Areas to Improve:
- ...
- ...

One line verdict:
..."""),]

)

critic_chain = reader_prompt | llm | parser






