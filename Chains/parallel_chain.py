from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langchain_core.runnables import RunnableParallel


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
    template = 'generate a short and simple notes from following text. \n {text}',
    input_variables = ['text']
)

prompt2 = PromptTemplate(
    template = 'generate 5 short question answers from following text. \n {text}',
    input_variables = ['text']
)

prompt3 = PromptTemplate(
    template = 'merge the provided notes and questions into a single document. \n notes-> {notes} and quiz->{quiz}',
    input_variables = ['notes', 'quiz']
)
parser = StrOutputParser()

parallel_chain = RunnableParallel({
    'notes' : prompt1 | model1 | parser,
    'quiz' : prompt2 | model2 | parser
})

merge_chain = prompt3 | model1 | parser
chain = parallel_chain | merge_chain

text = '''A minimum spanning tree (MST) or minimum weight spanning tree for a weighted, connected, and undirected graph is a spanning tree (no cycles and connects all vertices) that has minimum weight. The weight of a spanning tree is the sum of all edges in the tree.  

Below are the steps for finding MST using Kruskal's algorithm:

Sort all the edges in a non-decreasing order of their weight. 
Pick the smallest edge. Check if it forms a cycle with the spanning tree formed so far. If the cycle is not formed, include this edge. Else, discard it.  It uses the Disjoint Sets to detect cycles.
Repeat step 2 until there are (V-1) edges in the spanning tree.
It picks the minimum weighted edge at first and the maximum weighted edge at last. Thus we can say that it makes a locally optimal choice in each step in order to find the optimal solution. Hence this is a Greedy Algorithm.
Time Complexity: O(E * log E) or O(E * log V) 

Sorting of edges takes O(E*logE) time. 
After sorting, we iterate through all edges and apply the find-union algorithm. The find and union operations can take at most O(logV) time.
So overall complexity is O(E*logE + E*logV) time. 
The value of E can be at most O(V2), so O(logV) and O(logE) are the same. Therefore, the overall time complexity is O(E * logE) or O(E*logV)
Auxiliary Space: O(E+V), where V is the number of vertices and E is the number of edges in the graph.'''

result = chain.invoke({'text' : text})
chain.get_graph().print_ascii()