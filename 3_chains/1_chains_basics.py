from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser # this class is used to extract just the content part from the result i.e, we dont need to do result.content

load_dotenv()

model = ChatOpenAI(model="gpt-4")

prompt_template = ChatPromptTemplate.from_messages([
    ("system", "You are a facts expert who knows facts about {animal}."),
    ("human", "Tell me {fact_count} facts."),
])

# Create the combined chain using LangChain Expression Language (LCEL)
chain = prompt_template | model | StrOutputParser() # | :- this is a pipe operator which is used to combine the prompt template and the model and the output parser

#invoke the chain:- on invoking the chain all the components are executed in order
result = chain.invoke({
    "animal": "cat",
    "fact_count": 3
})

print(result) # as we are using StrOutputParser we dont need to do result.content