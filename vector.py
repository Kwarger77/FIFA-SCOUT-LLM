from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os 
import pandas as pd

df = pd.read_csv("male_players.csv")

# here i just Set up embeddings using Ollama's model
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

# just chiecking if we need to create a new database or use existing one
db_location = "./chroma_langchain_db"
add_docs = not os.path.exists(db_location)

# basically only processing docs if database doesn't exist yet
if add_docs:
    documents = []
    ids = []
    for i, row in df.iterrows():
        # doc for each player with names and ratings 
        document = Document(
            page_content = str(row.get("Name", "")) + " " + str(row.get("OVR", "")),
            metadata = {
                "Name": row.get("Name", ""),
                "Club": row.get("Club", ""),
                "Nation": row.get("Nation", ""),
                "Position": row.get("Position", ""),
                "OVR": row.get("OVR", ""),
                "Pace": row.get("Pace", ""),
                "Shooting": row.get("Shooting", ""),
                "Passing": row.get("Passing", ""),
                "Dribbling": row.get("Dribbling", ""),
                "Defending": row.get("Defending", ""),
                "Physicality": row.get("Physicality", "")
            },  
            id = str(i)
        )
        ids.append(str(i))
        documents.append(document)

# simply starting the vector store
vector_store = Chroma(
    collection_name="fifa_players",
    persist_directory=db_location,
    embedding_function=embeddings
)

# Now adding all documents to the database if it's new
if add_docs:
    vector_store.add_documents(documents=documents, ids=ids)

# Set up retriever to find top 5 similar players
retriever = vector_store.as_retriever(
    search_kwargs = {"k": 5}
)