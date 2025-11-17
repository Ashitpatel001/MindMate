from fastapi import FastAPI, HTTPException, Body
from pydantic import BaseModel
from rag_pipeline import create_chain

class AnalysisResponse(BaseModel):
    response: str

app = FastAPI(
    title="MindMate",
    description="A mental health companion.",
)


rag_chain = create_chain()

@app.post("/analyze", response_model=AnalysisResponse)
async def analyze_text(user_question: str = Body(..., embed=False)):
    print(f"Input received: {user_question}")

    if not user_question.strip():
        raise HTTPException(status_code=400, detail="Input cannot be empty.")

    try:
        rag_response = rag_chain.invoke({"question": user_question})
        return AnalysisResponse(response=rag_response)

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"An internal error occurred: {e}"
        )

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

@app.get("/")
async def root():
    return {"message": "Welcome to MindMate."}

