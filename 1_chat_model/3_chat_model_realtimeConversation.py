from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

llm = ChatOpenAI(model="gpt-4")

chatHistory = []

system_message = SystemMessage("You are a helpful AI assistant.")

chatHistory.append(system_message)

while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        break
    chatHistory.append(HumanMessage(content=user_input))

    result = llm.invoke(chatHistory)
    response = result.content
    chatHistory.append(AIMessage(content=response))

    print(f"AI: {response}")


print("_____MESSAGE HISTORY_____")
print(chatHistory)

