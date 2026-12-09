from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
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

chat_history = [
    SystemMessage(content="You are a helpful AI assistant.")
]
while(True):
    user_input = input("User: ")
    if user_input.lower() == "exit":
            break
    # chat_history.append(user_input)
    chat_history.append(
        HumanMessage(content=user_input + " /no_think")
    )
    
    # result = model.invoke(user_input + " /no_think")
    result = model.invoke(chat_history)
    response = result.content.replace("<think>", "").replace("</think>", "").strip()
    chat_history.append(AIMessage(content=response))
    print("AI:", response)

print("chat_history:", chat_history)