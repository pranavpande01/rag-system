"""
Response Generator Service - GPT-4 powered response generation
"""
import openai
from typing import List, Dict, Any
from config.settings import settings
import logging

logger = logging.getLogger(__name__)

class ResponseGenerator:
    def __init__(self):
        self.client = openai.AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
    
    async def generate_response(
        self, 
        original_question: str, 
        parsed_query: str, 
        relevant_chunks: List[Dict[str, Any]]
    ) -> str:
        """Generate response using GPT-4 with few-shot prompting"""
        try:
            context = self._build_context(relevant_chunks)
            
            system_prompt = self._get_system_prompt()
            user_prompt = self._build_user_prompt(original_question, parsed_query, context)
            
            response = await self.client.chat.completions.create(
                model="gpt-4",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                max_tokens=500,
                temperature=0.1
            )
            
            answer = response.choices[0].message.content.strip()
            
            logger.info(f"Generated response for question: '{original_question[:50]}...'")
            
            return answer
            
        except Exception as e:
            logger.error(f"Error generating response: {str(e)}")
            return "I apologize, but I encountered an error while generating a response to your question."
    
    def _build_context(self, relevant_chunks: List[Dict[str, Any]]) -> str:
        """Build context from relevant chunks"""
        if not relevant_chunks:
            return "No relevant information found in the document."
        
        context_parts = []
        for i, chunk in enumerate(relevant_chunks, 1):
            score = chunk.get('score', 0)
            text = chunk.get('text', '')
            context_parts.append(f"[Excerpt {i}, Relevance: {score:.3f}]\n{text}")
        
        return "\n\n".join(context_parts)
    
    def _get_system_prompt(self) -> str:
        """System prompt for response generation"""
        return """You are an expert document analyst providing accurate, helpful responses based on document content.

Your task:
1. Answer questions using ONLY the provided document excerpts
2. If information is not in the excerpts, clearly state this
3. Provide specific, factual responses with confidence scores when possible
4. Cite relevant excerpts by number when making claims
5. Be concise but comprehensive

Guidelines:
- Base answers strictly on provided context
- Use direct quotes when appropriate
- Indicate uncertainty if excerpts are unclear or conflicting
- Provide structured, well-formatted responses
- If no relevant information exists, say so clearly

Response format:
- Direct answer first
- Supporting details from excerpts
- Confidence level (High/Medium/Low) if applicable"""
    
    def _build_user_prompt(self, original_question: str, parsed_query: str, context: str) -> str:
        """Build user prompt with question and context"""
        return f"""Question: {original_question}

Parsed Query: {parsed_query}

Document Excerpts:
{context}

Please provide a comprehensive answer based on the document excerpts above."""