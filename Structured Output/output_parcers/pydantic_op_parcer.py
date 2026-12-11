from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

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

class Person(BaseModel):
    name: str = Field(description="The name of the person"),
    age: int = Field(ge=18, description="The age of the person")
    city: str = Field(description="The city where the person lives")

parser = PydanticOutputParser(pydantic_object=Person)
template = PromptTemplate(
    template = 'Generate the name, age and city of a fictional {place} person \n {format_instructions}',
    input_variables = ['place'],
    partial_variables = {'format_instructions': parser.get_format_instructions()}
)
# prompt = template.invoke({'place': 'Indian'})
# print(prompt)
# result = model.invoke(prompt)
# parsed_result = parser.parse(result.content)
# print(parsed_result)

chain = template | model | parser
result = chain.invoke({'place': 'Indian'})
print(result)