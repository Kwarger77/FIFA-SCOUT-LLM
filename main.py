from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever

# Load up the LLM
model = OllamaLLM(model="llama3.2")

# Prompt template that makes the AI act like a football agent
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

# Main chat loop
while True:
    print("\n\n========================================")
    question = input("Let's start searching for prospects! (bye to quit): ")
    print("\n\n") 
    
    # Exit condition
    if question == "bye":
        break

    # Get relevant players from the vector database
    reviews = retriever.invoke(question)
    
    # Generate response using the chain
    result = chain.invoke({"playerbase": reviews , "questions": question})

    print(result)