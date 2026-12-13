from langchain_community.document_loaders import WebBaseLoader
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = HuggingFacePipeline.from_model_id(
    model_id="Qwen/Qwen3-0.6B",
    task="text-generation",
    pipeline_kwargs=dict(temperature=0.7, max_new_tokens=256, return_full_text=False),
    model_kwargs={"trust_remote_code": True},
    device = 0
)
model = ChatHuggingFace(
    llm = llm
)

url = 'https://en.wikipedia.org/wiki/Ai'
loader = WebBaseLoader(url)

docs = loader.load()

print(len(docs))
# print(docs[0].page_content)

prompt = PromptTemplate(
    template = 'write a detailed report about the following content -> {content}',
    input_variables = ['content']
)
parser = StrOutputParser()

chain = prompt | model | parser
result = chain.invoke({'content': docs[0].page_content})
print(result)