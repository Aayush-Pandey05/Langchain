from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate # The langchain_core component is insatalled whebn we install the open ai lanchain model
from dotenv import load_dotenv

# We will be using this ChatPromptTemplate to make the langchain understand what are the prompt templates given by us 

load_dotenv()

llm = ChatOpenAI(model="gpt-4")

#Example 1: Simple Prompt Template

template = "Write a {tone} email to {company} expressing interest in the {position} position, mentioning {skill} as a key strength. Keep it to 4 lines max"
#This given template is understood by us and python but not langchain so we need to use the ChatPromptTemplate to make it understand

prompt_template = ChatPromptTemplate.from_template(template) #This will convert the template into a format that langchain can understand

prompt = prompt_template.invoke( # this will replace the values in the template with the values given in the dictionary
    {"tone":"professional",
    "company":"Google",
    "position":"Software Engineer",
    "skill":"problem-solving skills",}
)

result = llm.invoke(prompt)
print(result.content)

