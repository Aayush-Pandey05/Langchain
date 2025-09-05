from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain.schema.runnable import RunnableLambda, RunnableSequence
# RunnableLambda is a LangChain construct that wraps a Python function to make it "runnable" within a chain or sequence.


load_dotenv()

model = ChatOpenAI(model="gpt-4")

prompt_template = ChatPromptTemplate.from_messages([
    ("system", "You are a facts expert who knows facts about {animal}."),
    ("human", "Tell me {fact_count} facts."),
])


# Create individual runnables (steps in the chain)
format_prompt = RunnableLambda(lambda x: prompt_template.format_prompt(**x)) # **x is spreading the dictionary into key value pairs (it is basically replacing the placeholders in the prompt template with the values from the dictionary)
invoke_model = RunnableLambda(lambda x: model.invoke(x.to_messages())) 
parse_output = RunnableLambda(lambda x: x.content)

# Create the RunnableSequence (equivalent to the LCEL chain)
chain = RunnableSequence(first=format_prompt, middle=[invoke_model], last=parse_output)

# Run the chain
response = chain.invoke({"animal": "cat", "count": 2}) # this is basically thee x we are mentioning above 


# Output
print(response)