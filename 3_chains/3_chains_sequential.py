from dotenv import load_dotenv
from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser
from langchain.schema.runnable import RunnableLambda
from langchain_openai import ChatOpenAI

load_dotenv()

model = ChatOpenAI(model="gpt-4")

animal_facts_template = ChatPromptTemplate.from_messages([
    ("system", "You like telling facts and you tell facts about {animal}."),
    ("human", "Tell me {count} facts."),
])

translation_template = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a translator and convert the provided text into {language}."),
        ("human", "Translate the following text to {language}: {text}"),
    ]
)

count_words = RunnableLambda(lambda x : f"Word count: {len(x.split())}\n{x}")
prepare_for_translation = RunnableLambda(lambda output: {
    "text": output,
    "language": "French",
})

# Create the combined chain using LangChain Expression Language (LCEL)
chain = animal_facts_template | model | StrOutputParser() | prepare_for_translation | translation_template | model | StrOutputParser() 
# the string output that we get after the first StrOutputParser() is passed as the input to the prepare_for_translation, because as this is not in key value pair we cannot directly pass it to the template because it wont be able to replace the language and text

result = chain.invoke({
    "animal": "cat",
    "count": 2
})

print(result) # as we are using StrOutputParser we dont need to do result.content