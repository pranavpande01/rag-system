"""
API Endpoints for RAG System
"""
from fastapi import APIRouter, HTTPException, Depends, Header
from pydantic import BaseModel, HttpUrl
from typing import List, Optional
import asyncio
from services.document_loader import DocumentLoader
from services.parser import LLMParser
from services.retriever import VectorRetriever
from services.responder import ResponseGenerator
from db.crud import save_document, save_questions_responses
import logging

logger = logging.getLogger(__name__)
router = APIRouter()

class RAGRequest(BaseModel):
    documents: HttpUrl
    questions: List[str]

class RAGResponse(BaseModel):
    answers: List[str]

async def verify_auth(authorization: str = Header(...)):
    """Verify API key authorization"""
    if not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Invalid authorization header")
    
    api_key = authorization.split(" ")[1]
    # Add your API key validation logic here
    if not api_key:
        raise HTTPException(status_code=401, detail="Invalid API key")
    
    return api_key

@router.post("/run", response_model=RAGResponse)
async def run_rag_pipeline(
    request: RAGRequest,
    api_key: str = Depends(verify_auth)
):
    """Main RAG pipeline endpoint"""
    try:
        # Initialize services
        document_loader = DocumentLoader()
        llm_parser = LLMParser()
        vector_retriever = VectorRetriever()
        response_generator = ResponseGenerator()
        
        logger.info(f"Processing document: {request.documents}")
        
        # Step 1: Load and extract document content
        extracted_text = await document_loader.load_document(str(request.documents))
        
        # Step 2: Save document to database
        document_id = await save_document(str(request.documents), extracted_text)
        
        # Step 3: Parse questions using LLM
        parsed_queries = await llm_parser.parse_questions(request.questions)
        
        # Step 4: Create embeddings and store in vector DB
        chunk_ids = await vector_retriever.store_document_chunks(
            document_id, extracted_text
        )
        
        # Step 5: Retrieve relevant chunks for each question
        answers = []
        question_responses = []
        
        for i, (question, parsed_query) in enumerate(zip(request.questions, parsed_queries)):
            # Retrieve relevant chunks
            relevant_chunks = await vector_retriever.retrieve_relevant_chunks(
                parsed_query, top_k=5
            )
            
            # Generate response
            answer = await response_generator.generate_response(
                question, parsed_query, relevant_chunks
            )
            
            answers.append(answer)
            question_responses.append({
                "document_id": document_id,
                "query": question,
                "parsed_query": parsed_query,
                "response": answer,
                "metadata": {"relevant_chunks": len(relevant_chunks)}
            })
        
        # Step 6: Save questions and responses to database
        await save_questions_responses(question_responses)
        
        logger.info(f"Successfully processed {len(request.questions)} questions")
        
        return RAGResponse(answers=answers)
        
    except Exception as e:
        logger.error(f"Error in RAG pipeline: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@router.get("/status")
async def get_status():
    """Health check endpoint"""
    return {"status": "RAG service is running"}