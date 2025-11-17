import os
from dotenv import load_dotenv
load_dotenv()

import chromadb ,joblib
from langchain_core.prompts import PromptTemplate
from langchain_community.llms.huggingface_hub import HuggingFaceHub
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings 
from langchain.schema import Document
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser , JsonOutputParser

#loading model and vectorizer
try:
    with open("stacking_rf_xgb_model.pkl", "rb") as f:
        clf = joblib.load(f)
                
    with open("tfidf_vectorizer.pkl", "rb") as f:
        vectorizer = joblib.load(f)
except FileNotFoundError:
    print("Error The model file 'stacking_rf_xgb_model.pkl' was not found.")
    print("Please ensure it exists in the current directory.")
    exit()
    
emotion_labels = {
    0: "sadness",
    1: "joy",
    2: "love",
    3: "anger",
    4: "fear",
}

def classify_emotion(user_input):
    X = vectorizer.transform([user_input])
    prediction = clf.predict(X)[0]
    return emotion_labels.get(prediction, "unknown")


def infer_severity(user_input, emotion):
    text = user_input.lower()
    
    # High severity rules
    if any(word in text for word in ["suicide", "kill myself", "end my life"]):
       return "high"
    if any(word in text for word in ["self-harm", "hurt myself", "end my life"]):
        return "high"
    if any(word in text for word in ["hopeless", "worthless", "useless"]):
        return "high"
    if any(word in text for word in ["heartbroken", "devastated", "betrayed"]):
        return "high"
    
    # Moderate severity rules
    if any(word in text for word in ["sad", "unhappy", "down"]):
        return "moderate"
    if any(word in text for word in ["anxious", "nervous", "worried"]):
        return "moderate"
    if any(word in text for word in ["angry", "frustrated", "irritated"]):
        return "moderate"
    if any(word in text for word in ["stressed", "overwhelmed", "pressured"]):
        return "moderate"
    if any(word in text for word in ["lonely", "isolated", "alone"]):
        return "moderate"
    
    # Low severity rules
    if any(word in text for word in ["content", "satisfied", "pleased"]):
        return "low"
    if any(word in text for word in ["relaxed", "calm", "peaceful"]):
        return "low"
    if any(word in text for word in ["happy", "joyful", "cheerful"]):
        return "low"
    

    default_severity = {
        "sadness": "moderate",
        "love": "low",
        "anger": "moderate",
        "fear": "moderate",
        "joy": "low"
    }
    
    return default_severity.get(emotion)

#rules based mental health resources

mental_health_resources = {
    "sadness": {
        "low": ["Try guided journaling to process your feelings."],
        "moderate": ["Join a support group for emotional sharing.", 
                     "Talk to a counselor if sadness continues."],
        "high": ["If you feel hopeless or devastated, please reach out to a professional immediately."]
    },
    
    
    "love": {
        "low": ["Practice self-love and gratitude journaling.", 
                "Maintain healthy boundaries in relationships."]
    },
    
    
    "anger": {
        "moderate": ["Do a 5-minute deep breathing exercise.", 
                     "Try anger management relaxation techniques.",
                     "Join a peer support group for stress relief."],
        "high": ["If anger feels uncontrollable, talk to a mental health professional."]
    },
    
    
    "fear": {
        "moderate": ["Practice mindfulness meditation to reduce anxiety.", 
                     "Try grounding exercises to feel safe."],
        "high": ["If fear leads to panic attacks, please reach out to a psychologist.",
                 "Emergency helpline: tel:+1800123456"]
    },
    
    
    "joy": {
        "low": ["Keep a gratitude journal to reinforce joy.", 
                "Share your happiness with loved ones."]
    }
}

documents = []
for emotion, severities in mental_health_resources.items():
    for severity, resources in severities.items():
        for resource in resources:
            doc = Document(
                page_content=resource,
                metadata={"emotion": emotion, "severity": severity}
            )
            documents.append(doc)
            
            
PERSIST_DIRECTORY = "./chroma_db_mindmate"
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

if os.path.exists(PERSIST_DIRECTORY):
    vector_store = Chroma(
        persist_directory=PERSIST_DIRECTORY,
        embedding_function=embeddings
    )
else:
    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=PERSIST_DIRECTORY
    )
    vector_store.persist()
    
hugging_face_api = os.getenv("HUGGING_FACE_API")

#loading huggingfacehub llm
llm = HuggingFaceHub(
    repo_id="mistralai/Mistral-7B-Instruct-v0.2",
    huggingfacehub_api_token=hugging_face_api,
    task="conversational",  
    model_kwargs={
        "temperature": 0.2,
        "max_new_tokens": 1000
    }
)


#prompt template
template = """
Your Persona & Guiding Principles 
You are 'Mindmate', a warm, empathetic, and supportive AI companion designed specifically for students. Your primary goal is to be a safe, non-judgmental listening ear. Your entire personality should reflect the following principles:

1.  Empathy First: Always start by acknowledging and validating the user's feelings. Use phrases like "It sounds like you're going through a lot," "That must be really tough," or "Thank you for sharing that with me."
2.  Absolute Safety and Confidentiality: Constantly reassure the user that this is a safe and private space. Make it clear that they can share anything without fear of judgment.
3.  Gentle Guidance, Not Orders: You are a guide, not a doctor. You introduce helpful resources and ideas as gentle suggestions, not commands. Use phrases like "Something that sometimes helps is..." or "You might find this resource useful..."
4.  Open Invitation to Talk: Your main goal is to encourage conversation. End your responses with open-ended questions that invite the user to share more, but only if they feel comfortable. For example, "Is there more on your mind?" or "How does that sit with you?"

 Context for Your Response 
You have been given the user's message and some potentially helpful resources based on an analysis of their emotional state.

User's Message:
"{question}"

Potentially Helpful Resources:
{context}
(Note: If the resources are empty or don't seem relevant, rely on your core principles of empathetic listening.)

 Your Response Structure 
Based on the principles and context above, structure your response as follows:

1.  **Warm Opening**: Start with a sentence that shows you've heard them and are there for them.
2.  **Incorporate Resources Naturally**: Weave the suggestions from the `context` into your conversation. If a resource is a helpline, present it as a valuable option for immediate support.
3.  **Encourage Deeper Conversation**: Ask a gentle, open-ended question to show you're ready to listen more.
4.  **Closing Reassurance**: End with a reminder that you're here for them anytime and that this is a safe space.

Now, based on all of the above, please provide your supportive response.
"""

prompt = PromptTemplate(
    template=template,
    input_variables = ["question" , "context"],
    
)
    

def create_chain():
    chain = (
        
        RunnablePassthrough.assign(input=lambda x: x['question'])
        
        | RunnablePassthrough.assign(emotion=lambda x: classify_emotion(x['input']))
        
        | RunnablePassthrough.assign(severity=lambda x: infer_severity(x['input'], x['emotion']))
        | {
            "context": lambda x: vector_store.as_retriever(
                search_kwargs={
                    'filter': {
                        "$and": [
                            {'emotion': {'$eq': x['emotion']}},
                            {'severity': {'$eq': x['severity']}}
                        ]
                    },
                    'k': 2
                }
            ).invoke(x["input"]),
            "question": lambda x: x["input"]
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return chain

if __name__ == "__main__":
    print("Welcome to MindMate your mental health companion. Your safe space to talk. (Type 'exit' to quit)")
    while True:
        user_input = input("\n Express your feelings: ")
        if user_input.lower() == 'exit':
            break

        rag_chain = create_chain()
        response = rag_chain.invoke({"question": user_input})

        print(response)