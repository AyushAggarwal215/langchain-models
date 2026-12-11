from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from dotenv import load_dotenv 
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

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
parcer = JsonOutputParser()
template = PromptTemplate(
    template="Give me the name, age and city of frictional character. \n {format_instructions}",
    input_variables=[],
    partial_variables={"format_instructions": parcer.get_format_instructions()}
)

# prompt = template.format()

# result = model.invoke(prompt)
# # print(result)
# parsed_result = parcer.parse(result.content)
# print(parsed_result)
# print(type(parsed_result))

chain = template | model | parcer
result = chain.invoke({})
print(result)
print(type(result))