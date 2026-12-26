# importing modules
from google import genai
from google.genai import types
from dotenv import load_dotenv
import numpy as np
import chromadb
from pypdf import PdfReader
load_dotenv()

client = genai.Client()



# resp = client.models.embed_content(
#     model="gemini-embedding-001",
#     contents="I love dogs"
# )

# numbers = resp.embeddings[0].values
# print(len(numbers))
# print(numbers[:5])

def embed(text):
    resp = client.models.embed_content(model="gemini-embedding-001", contents=text)
    return np.array(resp.embeddings[0].values)

# def similarity(a,b):
#     return np.dot(a, b)/(np.linalg.norm(a)*np.linalg.norm(b))


# dog = embed("I love dogs")
# print(similarity(dog, embed("Puppies are my favourite")))
# print(similarity(dog, embed("the stock market fell today")))


notes = []

# notes = [
#     "My exam is on Monday.",
#     "I need to buy milk and eggs.",
#     "Python lists can store many items.",
# ]

# note_embs=[]

# with open("notes.txt","r") as f:
#     notes = [line.strip() for line in f if line.strip()]

def make_chunks(text, size=50, overlap=10):
    words = text.split()
    chunks = []
    for i in range(0, len(words), size - overlap):
        chunks.append(" ".join(words[i:i+size]))
    return chunks

# with open("doc.txt","r", encoding="utf-8") as f:
#     notes = make_chunks(f.read(), size=50, overlap=10)


reader = PdfReader("doc.pdf")
text = " ".join(page.extract_text() for page in reader.pages)
notes = make_chunks(text)

print(len(notes),"chunks")

# question = "What should I get from the shop?"

# quest_emb = embed(question)
# final_score = 0
# best_note = ""
# for note in notes:
#     note_emb = embed(note)
#     note_embs.append(note_emb)

    # sim_score = similarity(quest_emb, note_emb)
    # if sim_score>final_score:
    #     final_score = sim_score
    #     best_note = note

# print(final_score)
# print(best_note)

# prompt = f'''Answer using only this note.
# Note: {best_note}
# Question: {question}
# '''

# resp = client.models.generate_content(
#     model="gemini-3.5-flash-lite",
#     contents=prompt
# )
# print(resp.text)



db = chromadb.PersistentClient(path="db")
collection = db.get_or_create_collection("doc")

if collection.count() == 0:
    collection.add(
        ids=[str(i) for i in range(len(notes))],
        documents=notes,
        embeddings=[embed(n).tolist() for n in notes]
    )

# results = collection.query(query_embeddings=[quest_emb.tolist()], n_results=3)
# context = "\n".join(results["documents"][0])


while True:
    final_score = 0
    prompt_user = input("Enter your prompt: ")

    if prompt_user=="quit":
        break

    quest_emb = embed(prompt_user)
    results = collection.query(query_embeddings=[quest_emb.tolist()], n_results=3)
    context = "\n".join(results["documents"][0])

    # scores = []
    # for note, note_emb in zip(notes, note_embs):
    #     scores.append((similarity(quest_emb, note_emb), note))

        # sim_score = similarity(quest_emb, note_emb)
        
        # if sim_score>final_score:
        #     final_score = sim_score
        #     best_note = note

    # scores.sort(reverse=True)
    # top_notes = [note for score, note in scores[:3]]
    # context = "\n".join(top_notes)

    prompt = f'''Answer using only these notes.
        Notes: {context}
        Question: {prompt_user}
    '''

    resp = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    print(resp.text)
    
    print("\n--- Sources ---")
    for doc in results["documents"][0]:
        print("-", doc[:100], "...")
