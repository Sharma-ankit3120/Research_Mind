import logging

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import MessagesPlaceholder
from errors import ConfigurationError, friendly_error_message

logger = logging.getLogger(__name__)


def run_research_pipeline(topic:str)-> dict:
    from agents import writer_chain, critic_chain, llm
    from tools import search_research_topic, scrape_first_search_result

    state = {} # create a local memory




    #Search Agent is working

    print("\n" + "=" * 50)
    print("Step 1 - search agent is working")
    print("="*50)

    state['search_results'] = search_research_topic(topic)

    print("\n Search Results: \n", state['search_results'][:800])






    # Read agent is working 

    print("\n" + "=" * 50)
    print("Step 2 - Read agent is scraping top resources")
    print("="*50)

    state['scraped_content'] = scrape_first_search_result(state['search_results'])

    print("\n Scraped Content: \n", state['scraped_content'][:800])






    # writer chain is working now

    print("\n" + "=" * 50)
    print("Step 3 - Read agent is scraping top resources")
    print("="*50)
    
    research_combined = (
        f"Search Results : \n {state['search_results'][:6000]} \n\n"
        f"Detailed Scraped Content: \n {state['scraped_content'][:3000]}\n"
    )

    state["report"] = writer_chain.invoke({
        "topic" :topic,
        "research" : research_combined
    })

    print("\n final Report: \n", state["report"])






    # critic report

    print("\n" + "=" * 50)
    print("Step 4 - Read agent is scraping top resources")
    print("="*50)
    

    state["feedback"] = critic_chain.invoke({
        "report":state['report']
    })

    print("\n Critic Report: \n", state["feedback"])


    #### Chat Q/A starts from here

    context = f"""
    TOPIC:{topic}

    ================ FINAL REPORT ==================
    {state["report"]}

    ================ REVIEW ========================
    {state["feedback"]}
    """

    chat_prompt = ChatPromptTemplate.from_messages([
        ("system",
"""
You are an AI Research Assistant.

You have already completed research on a topic.

You are given:

• Search Results
• Scraped Articles
• Final Report
• Critic Review

Your job is to answer the user's questions.

Rules:

1. First use the provided research context.

2. If the answer exists in the context,
answer using it.

3. If some information is missing,
use your own knowledge to complete the explanation.

4. Never hallucinate facts.

5. If something is uncertain,
say it is uncertain.

6. Explain concepts clearly.

7. Maintain conversation history.

Research Context:

{context}
"""
),
    (MessagesPlaceholder(variable_name="chat_history")),
    ("human","{question}")
        ])
    
    

    chat_chain = chat_prompt | llm 

    chat_history = []

    print("\n")
    print("="*60)        
    print("Research Chat Started")
    print("Type 'exit', 'quit', or 'bye' to quit")
    print("="*60)

    while True:

        question = input("\nUser: ")
        if question.lower() in ["exit","quit","bye"]:
            print("\nExiting the research chat. Goodbye!")
            break

        try:
            response = chat_chain.invoke({
                "context": context,
                "chat_history": chat_history,
                "question": question
            })
        
            print("\nAssistant:\n")
            print(response.content)

            chat_history.append(HumanMessage(content=question))
            chat_history.append(AIMessage(content=response.content))

        except Exception as error:
            logger.exception("Research chat response failed")
            print(f"\n{friendly_error_message(error)}")
            

    return state










    


if __name__ == "__main__":
    topic = input("\n Enter a research topic")
    try:
        run_research_pipeline(topic)
    except ConfigurationError as error:
        print(f"\nHi! {error}")
    except Exception as error:
        logger.exception("Research pipeline failed")
        print(f"\n{friendly_error_message(error)}")





