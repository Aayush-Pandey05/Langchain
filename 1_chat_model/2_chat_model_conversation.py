from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

llm = ChatOpenAI(model="gpt-4")

messages = [
    SystemMessage("You are an innovative chef who specializes in creating innovative recipies from leftover food."),
    HumanMessage("I have some leftover chicken and rice. What can I make with it?")
]

result = llm.invoke(messages)

print(result.content)