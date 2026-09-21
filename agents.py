import os

from langchain.agents import create_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_mistralai import ChatMistralAI
from tools import web_search, scrape_url
from dotenv import load_dotenv
load_dotenv()
import streamlit as st

llm = ChatMistralAI(
    model_name="ministral-14b-2512",
    api_key=st.secrets["MISTRAL_API_KEY"]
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

writer_chain = writer_prompt | llm | parser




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

critic_chain =  reader_prompt | llm | parser






