from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence, RunnableParallel

load_dotenv()

llm = HuggingFacePipeline.from_model_id(
    model_id="Qwen/Qwen3-0.6B",
    task="text-generation",
    pipeline_kwargs=dict(temperature=0.7, max_new_tokens=256, return_full_text=False),
    model_kwargs={"trust_remote_code": True},
    # device = 0
)
model1 = ChatHuggingFace(
    llm = llm
)
model2 = ChatHuggingFace(
    llm = llm
)
prompt1 = PromptTemplate(
    template = 'Generate a tweet about a {topic}',
    input_variables = ['topic']
)
prompt2 = PromptTemplate(
    template = 'Generate a LinkedIn post about a {topic}',
    input_variables = ['topic']
)
parser = StrOutputParser()
parallel_chain = RunnableParallel({
    'tweet' : RunnableSequence(prompt1, model1, parser),
    'linkedin' : RunnableSequence(prompt2, model2, parser)
})
parallel_result = parallel_chain.invoke({'topic': 'AI'})
print(parallel_result)