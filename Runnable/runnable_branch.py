from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough, RunnableLambda, RunnableBranch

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

ptompt1 = PromptTemplate(
    template = 'write a detailed report about a {topic}',
    input_variables = ['topic']
)
prompt2 = PromptTemplate(
    template = 'summarize the following report -> {report}',
    input_variables = ['report']
)

parser = StrOutputParser()

report_generation = RunnableSequence(ptompt1, model, parser)
branch_chain = RunnableBranch(
    (lambda x: len(x.split()) > 100, RunnableSequence(prompt2, model, parser)),
    RunnablePassthrough()
)
chain = RunnableSequence(report_generation, branch_chain)
result = chain.invoke({'topic': 'AI'})
print(result)