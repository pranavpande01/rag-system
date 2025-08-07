"""
Database CRUD Operations
"""
from sqlalchemy.orm import Session
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from db.models import Base, Document, Question
from config.settings import settings
from typing import List, Dict, Any
import logging

logger = logging.getLogger(__name__)

# Database setup
engine = create_engine(settings.DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def get_db():
    """Get database session"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def init_db():
    """Initialize database tables"""
    Base.metadata.create_all(bind=engine)
    logger.info("Database tables created")

async def save_document(url: str, extracted_text: str) -> int:
    """Save document to database and return document ID"""
    db = SessionLocal()
    try:
        document = Document(
            url=url,
            extracted_text=extracted_text
        )
        db.add(document)
        db.commit()
        db.refresh(document)
        
        logger.info(f"Saved document with ID: {document.id}")
        return document.id
        
    except Exception as e:
        logger.error(f"Error saving document: {e}")
        db.rollback()
        raise
    finally:
        db.close()

async def save_questions_responses(question_responses: List[Dict[str, Any]]):
    """Save questions and responses to database"""
    db = SessionLocal()
    try:
        for qr in question_responses:
            question = Question(
                document_id=qr['document_id'],
                query=qr['query'],
                parsed_query=qr['parsed_query'],
                response=qr['response'],
                metadata=qr['metadata']
            )
            db.add(question)
        
        db.commit()
        logger.info(f"Saved {len(question_responses)} question-response pairs")
        
    except Exception as e:
        logger.error(f"Error saving questions/responses: {e}")
        db.rollback()
        raise
    finally:
        db.close()

async def get_document_by_id(document_id: int) -> Document:
    """Retrieve document by ID"""
    db = SessionLocal()
    try:
        document = db.query(Document).filter(Document.id == document_id).first()
        return document
    finally:
        db.close()

async def get_questions_by_document_id(document_id: int) -> List[Question]:
    """Get all questions for a document"""
    db = SessionLocal()
    try:
        questions = db.query(Question).filter(Question.document_id == document_id).all()
        return questions
    finally:
        db.close()

async def get_recent_documents(limit: int = 10) -> List[Document]:
    """Get recent documents"""
    db = SessionLocal()
    try:
        documents = db.query(Document).order_by(Document.timestamp.desc()).limit(limit).all()
        return documents
    finally:
        db.close()