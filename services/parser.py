"""
LLM Parser Service - GPT-4 powered query parsing and structuring
"""
import openai
from typing import List
from config.settings import settings
import logging
import json

logger = logging.getLogger(__name__)

class LLMParser:
    def __init__(self):
        openai.api_key = settings.OPENAI_API_KEY
        self.client = openai.AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
    
    async def parse_questions(self, questions: List[str]) -> List[str]:
        """Parse and normalize questions using GPT-4"""
        try:
            parsed_queries = []
            
            for question in questions:
                parsed_query = await self._parse_single_question(question)
                parsed_queries.append(parsed_query)
            
            return parsed_queries
            
        except Exception as e:
            logger.error(f"Error parsing questions: {str(e)}")
            raise
    
    async def _parse_single_question(self, question: str) -> str:
        """Parse a single question to extract structured query"""
        system_prompt = """You are an expert at analyzing and structuring questions for document retrieval.
        
Your task is to:
1. Extract the key concepts and entities from the question
2. Identify the type of information being requested
3. Reformulate the question as a clear, structured query optimized for semantic search
4. Preserve the original intent while making it more searchable

Guidelines:
- Convert vague questions to specific, searchable terms
- Extract key entities, concepts, and relationships
- Add context that would help in document retrieval
- Keep the core meaning intact
- Make it suitable for vector similarity search

Return only the structured query, nothing else."""

        user_prompt = f"""Original question: "{question}"

Please provide a structured, searchable version of this question."""

        try:
            response = await self.client.chat.completions.create(
                model="gpt-4",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                max_tokens=150,
                temperature=0.1
            )
            
            parsed_query = response.choices[0].message.content.strip()
            
            logger.info(f"Parsed question: '{question}' -> '{parsed_query}'")
            
            return parsed_query
            
        except Exception as e:
            logger.error(f"Error parsing question '{question}': {str(e)}")
            # Fallback to original question if parsing fails
            return question