from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough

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
prompt = PromptTemplate(
    template = 'write a joke about a {topic}',
    input_variables = ['topic']
)

prompt2 = PromptTemplate(
    template = 'explain the following joke -> {joke}',
    input_variables = ['joke']
)

parser = StrOutputParser()

Joke_generator = RunnableSequence(prompt, model1, parser)
# joke_explainer = RunnableSequence(prompt2, model1, parser)
parallel_chain = RunnableParallel({
    'joke' : RunnablePassthrough(),
    'explanation' : RunnableSequence(prompt2, model1, parser)
})

chain = RunnableSequence(Joke_generator, parallel_chain)
result = chain.invoke({'topic': 'cat'})
print(result)