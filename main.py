from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever

# loading up the llm. Decided to try with a locally run llama3.2 model
model = OllamaLLM(model="llama3.2")

#Here i use contextual and role prompting 
template ="""
You are an experienced football agent with more than 20 years of experience in the industry. 
Your task is to provide advice to professional teams on player acquisitions, contract negotiations, and market trends. 
When responding, consider the financial implications, player performance statistics, and team dynamics.

Here is the player data you need to analyze to provide your advice: {playerbase}

Here are some specific questions to guide your analysis: {questions}
"""

prompt = ChatPromptTemplate.from_template(template)

# Chain the prompt and model together
chain = prompt | model

# just a basic main chat loop. Nothing fancy
while True:
    print("\n\n========================================")
    question = input("Let's start searching for prospects! (bye to quit): ")
    print("\n\n") 
    
    # Exit condition
    if question == "bye":
        break

    # Getting  relevant players from the vector database i set up
    reviews = retriever.invoke(question)
    
    # basically generating a response using the chain
    result = chain.invoke({"playerbase": reviews , "questions": question})

    print(result)