"""
Vector Retriever Service - Pinecone and FAISS integration for semantic search
"""
import pinecone
import faiss
import numpy as np
import openai
from typing import List, Dict, Any
from langchain.text_splitter import RecursiveCharacterTextSplitter
from config.settings import settings
import logging
import pickle
import os

logger = logging.getLogger(__name__)

class VectorRetriever:
    def __init__(self):
        self.openai_client = openai.AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )
        
        # Initialize Pinecone
        try:
            pinecone.init(
                api_key=settings.PINECONE_API_KEY,
                environment=settings.PINECONE_ENVIRONMENT
            )
            self.pinecone_index = pinecone.Index(settings.PINECONE_INDEX_NAME)
            self.use_pinecone = True
            logger.info("Pinecone initialized successfully")
        except Exception as e:
            logger.warning(f"Pinecone initialization failed: {e}. Using FAISS fallback.")
            self.use_pinecone = False
            self._init_faiss()
    
    def _init_faiss(self):
        """Initialize FAISS index for local vector storage"""
        self.dimension = 1536  # OpenAI embedding dimension
        self.faiss_index = faiss.IndexFlatIP(self.dimension)  # Inner product for cosine similarity
        self.document_store = {}  # Store document metadata
        self.faiss_index_path = "faiss_index.bin"
        self.metadata_path = "document_metadata.pkl"
        
        # Load existing index if available
        if os.path.exists(self.faiss_index_path):
            self.faiss_index = faiss.read_index(self.faiss_index_path)
            with open(self.metadata_path, 'rb') as f:
                self.document_store = pickle.load(f)
            logger.info("FAISS index loaded from disk")
    
    async def get_embedding(self, text: str) -> List[float]:
        """Generate embeddings using OpenAI"""
        try:
            response = await self.openai_client.embeddings.create(
                model="text-embedding-ada-002",
                input=text
            )
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"Error generating embedding: {e}")
            raise
    
    async def store_document_chunks(self, document_id: int, text: str) -> List[str]:
        """Split document into chunks and store embeddings"""
        try:
            # Split text into chunks
            chunks = self.text_splitter.split_text(text)
            chunk_ids = []
            
            if self.use_pinecone:
                chunk_ids = await self._store_chunks_pinecone(document_id, chunks)
            else:
                chunk_ids = await self._store_chunks_faiss(document_id, chunks)
            
            logger.info(f"Stored {len(chunks)} chunks for document {document_id}")
            return chunk_ids
            
        except Exception as e:
            logger.error(f"Error storing document chunks: {e}")
            raise
    
    async def _store_chunks_pinecone(self, document_id: int, chunks: List[str]) -> List[str]:
        """Store chunks in Pinecone"""
        chunk_ids = []
        vectors = []
        
        for i, chunk in enumerate(chunks):
            chunk_id = f"doc_{document_id}_chunk_{i}"
            embedding = await self.get_embedding(chunk)
            
            vectors.append({
                "id": chunk_id,
                "values": embedding,
                "metadata": {
                    "document_id": document_id,
                    "chunk_index": i,
                    "text": chunk[:1000]  # Store first 1000 chars for retrieval
                }
            })
            chunk_ids.append(chunk_id)
        
        # Upload to Pinecone in batches
        batch_size = 100
        for i in range(0, len(vectors), batch_size):
            batch = vectors[i:i + batch_size]
            self.pinecone_index.upsert(vectors=batch)
        
        return chunk_ids
    
    async def _store_chunks_faiss(self, document_id: int, chunks: List[str]) -> List[str]:
        """Store chunks in FAISS"""
        chunk_ids = []
        embeddings = []
        
        for i, chunk in enumerate(chunks):
            chunk_id = f"doc_{document_id}_chunk_{i}"
            embedding = await self.get_embedding(chunk)
            
            embeddings.append(embedding)
            self.document_store[len(self.document_store)] = {
                "id": chunk_id,
                "document_id": document_id,
                "chunk_index": i,
                "text": chunk
            }
            chunk_ids.append(chunk_id)
        
        # Add embeddings to FAISS index
        embeddings_array = np.array(embeddings, dtype=np.float32)
        # Normalize for cosine similarity
        faiss.normalize_L2(embeddings_array)
        self.faiss_index.add(embeddings_array)
        
        # Save index and metadata
        faiss.write_index(self.faiss_index, self.faiss_index_path)
        with open(self.metadata_path, 'wb') as f:
            pickle.dump(self.document_store, f)
        
        return chunk_ids
    
    async def retrieve_relevant_chunks(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Retrieve most relevant chunks for query"""
        try:
            if self.use_pinecone:
                return await self._retrieve_pinecone(query, top_k)
            else:
                return await self._retrieve_faiss(query, top_k)
        except Exception as e:
            logger.error(f"Error retrieving chunks: {e}")
            return []
    
    async def _retrieve_pinecone(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """Retrieve from Pinecone"""
        query_embedding = await self.get_embedding(query)
        
        results = self.pinecone_index.query(
            vector=query_embedding,
            top_k=top_k,
            include_metadata=True
        )
        
        chunks = []
        for match in results['matches']:
            chunks.append({
                "id": match['id'],
                "text": match['metadata']['text'],
                "score": match['score'],
                "document_id": match['metadata']['document_id'],
                "chunk_index": match['metadata']['chunk_index']
            })
        
        return chunks
    
    async def _retrieve_faiss(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """Retrieve from FAISS"""
        query_embedding = await self.get_embedding(query)
        query_vector = np.array([query_embedding], dtype=np.float32)
        faiss.normalize_L2(query_vector)
        
        scores, indices = self.faiss_index.search(query_vector, top_k)
        
        chunks = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0 and idx in self.document_store:
                doc_data = self.document_store[idx]
                chunks.append({
                    "id": doc_data['id'],
                    "text": doc_data['text'],
                    "score": float(score),
                    "document_id": doc_data['document_id'],
                    "chunk_index": doc_data['chunk_index']
                })
        
        return chunks