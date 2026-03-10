from langchain_core.messages import HumanMessage
from agents.job_search_agent import agent

def main():
    result = agent.invoke({
        "messages": HumanMessage(content="Search for open Backend Developer intern roles at Big Companies.")
    })
    print(result)

if __name__ == "__main__":
    main()