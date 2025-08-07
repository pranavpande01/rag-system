"""
Embedding Utilities for vector operations
"""
import numpy as np
from typing import List, Tuple
from sklearn.metrics.pairwise import cosine_similarity
import logging

logger = logging.getLogger(__name__)

class EmbeddingUtils:
    
    @staticmethod
    def cosine_similarity_score(embedding1: List[float], embedding2: List[float]) -> float:
        """Calculate cosine similarity between two embeddings"""
        try:
            vec1 = np.array(embedding1).reshape(1, -1)
            vec2 = np.array(embedding2).reshape(1, -1)
            
            similarity = cosine_similarity(vec1, vec2)[0][0]
            return float(similarity)
        except Exception as e:
            logger.error(f"Error calculating cosine similarity: {e}")
            return 0.0
    
    @staticmethod
    def normalize_embedding(embedding: List[float]) -> List[float]:
        """Normalize embedding vector to unit length"""
        try:
            vec = np.array(embedding)
            norm = np.linalg.norm(vec)
            if norm == 0:
                return embedding
            normalized = vec / norm
            return normalized.tolist()
        except Exception as e:
            logger.error(f"Error normalizing embedding: {e}")
            return embedding
    
    @staticmethod
    def batch_cosine_similarity(query_embedding: List[float], 
                               embeddings: List[List[float]]) -> List[float]:
        """Calculate cosine similarity between query and batch of embeddings"""
        try:
            query_vec = np.array(query_embedding).reshape(1, -1)
            embedding_matrix = np.array(embeddings)
            
            similarities = cosine_similarity(query_vec, embedding_matrix)[0]
            return similarities.tolist()
        except Exception as e:
            logger.error(f"Error calculating batch cosine similarity: {e}")
            return [0.0] * len(embeddings)
    
    @staticmethod
    def get_top_k_similar(query_embedding: List[float], 
                         embeddings: List[List[float]], 
                         k: int = 5) -> List[Tuple[int, float]]:
        """Get top k most similar embeddings with their indices and scores"""
        try:
            similarities = EmbeddingUtils.batch_cosine_similarity(query_embedding, embeddings)
            
            # Get indices sorted by similarity (descending)
            sorted_indices = np.argsort(similarities)[::-1]
            
            # Return top k with scores
            top_k = []
            for i in range(min(k, len(sorted_indices))):
                idx = sorted_indices[i]
                score = similarities[idx]
                top_k.append((int(idx), float(score)))
            
            return top_k
        except Exception as e:
            logger.error(f"Error getting top k similar: {e}")
            return []
    
    @staticmethod
    def filter_by_threshold(similarities: List[Tuple[int, float]], 
                           threshold: float = 0.7) -> List[Tuple[int, float]]:
        """Filter results by similarity threshold"""
        return [(idx, score) for idx, score in similarities if score >= threshold]
    
    @staticmethod
    def average_embeddings(embeddings: List[List[float]]) -> List[float]:
        """Calculate average of multiple embeddings"""
        try:
            if not embeddings:
                return []
            
            embedding_matrix = np.array(embeddings)
            avg_embedding = np.mean(embedding_matrix, axis=0)
            return avg_embedding.tolist()
        except Exception as e:
            logger.error(f"Error averaging embeddings: {e}")
            return embeddings[0] if embeddings else []