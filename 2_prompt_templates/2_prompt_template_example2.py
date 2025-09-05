# EXAMPLE 2:-

from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

llm = ChatOpenAI(model="gpt-4")

messages = [ # This is a list of tuples where the first element is the role (system or human) and the second element is the message
    ("system", "You are a comedian who tells jokes about {topic}."),
    ("human", "Tell me {joke_count} jokes.")
]

prompt_template = ChatPromptTemplate.from_messages(messages)
prompt = prompt_template.invoke(
    {
        "topic": "AI",
        "joke_count": 3
    }
)
result = llm.invoke(prompt)
print(result.content)