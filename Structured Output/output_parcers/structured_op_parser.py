from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from dotenv import load_dotenv 
from langchain_core.prompts import PromptTemplate
from langchain_classic.output_parsers import StructuredOutputParser, ResponseSchema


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

schema = [
    ResponseSchema(name = 'Fact_1', description = 'fact 1 about the topic'),
    ResponseSchema(name = 'Fact_2', description = 'fact 2 about the topic'),
    ResponseSchema(name = 'Fact_3', description = 'fact 3 about the topic')
]
parser = StructuredOutputParser.from_response_schemas(schema)
template = PromptTemplate(
    template = 'Give 3 facts about {topic} in the following format: \n {format_instructions}',
    input_variables = ['topic'],
    partial_variables = {'format_instructions': parser.get_format_instructions()}
)

# prompt = template.invoke({'topic': 'whitebox testing'})
# result = model.invoke(prompt)
# parsed_result = parser.parse(result.content)
# print(parsed_result)

chain = template | model | parser
result = chain.invoke({'topic': 'whitebox testing'})
print(result)