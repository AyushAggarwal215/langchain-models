from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
load_dotenv()

llm = HuggingFacePipeline.from_model_id(
    model_id="Qwen/Qwen3-0.6B",
    task="text-generation",
    pipeline_kwargs=dict(temperature=0.7, max_new_tokens=256),
    model_kwargs={"trust_remote_code": True},
    device = 0
)
model = ChatHuggingFace(
    llm = llm
)

while(True):
    user_input = input("User: ")
    if user_input.lower() == "exit":
        break
    # result = model.invoke(user_input + " /no_think")
    result = model.invoke([HumanMessage(content=user_input + " /no_think")])
    print("AI:", result.content)