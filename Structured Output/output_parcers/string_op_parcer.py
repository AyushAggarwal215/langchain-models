from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from dotenv import load_dotenv 
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = HuggingFacePipeline.from_model_id(
    model_id="Qwen/Qwen3-0.6B",
    task="text-generation",
    # pipeline_kwargs=dict(temperature=0.7, max_new_tokens=256, return_full_text=False),
    # model_kwargs={"trust_remote_code": True},
    device = 0
)
model = ChatHuggingFace(
    llm = llm
)

template1 = PromptTemplate(
    template="write a detailed report on {topic}",
    input_variables=["topic"]
)
template2 = PromptTemplate(
    template="write a 5 lined summary on the followin text. \n {text}",
    input_variables=["text "]
)

# prompt1 = template1.invoke({'topic': 'whitebox testing'})
# result1 = model.invoke(prompt1)
# prompt2 = template2.invoke({'text': result1.content})
# result2 = model.invoke(prompt2)
# print(result1.content)
# print(result2.content)

parser = StrOutputParser()

chain = template1 | model | parser | template2 | model | parser

result = chain.invoke({'topic': 'whitebox testing'})

print(result)