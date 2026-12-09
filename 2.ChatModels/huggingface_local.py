from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

llm = HuggingFacePipeline.from_model_id(
    model_id="MinimaLabs/KLM-1.6-Chat",
    task="text-generation",
    pipeline_kwargs=dict(temperature=0.7, max_new_tokens=256),
    model_kwargs={"trust_remote_code": True}
)
model = ChatHuggingFace(
    llm = llm
)

result = model.invoke("Write a short poem about the beauty of nature.")

print(result.content)