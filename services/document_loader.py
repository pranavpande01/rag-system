"""
Document Loader Service - PDF, DOCX, Email processing
"""
import aiohttp
import tempfile
import os
from typing import str
import fitz  # PyMuPDF
from docx import Document
import email
import extract_msg
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

class DocumentLoader:
    def __init__(self):
        self.supported_types = {'.pdf', '.docx', '.doc', '.eml', '.msg'}
    
    async def load_document(self, url: str) -> str:
        """Download and extract text from document URL"""
        try:
            # Download file
            file_path = await self._download_file(url)
            
            # Detect file type and extract text
            file_extension = Path(file_path).suffix.lower()
            
            if file_extension == '.pdf':
                text = self._extract_pdf(file_path)
            elif file_extension in ['.docx', '.doc']:
                text = self._extract_docx(file_path)
            elif file_extension == '.eml':
                text = self._extract_eml(file_path)
            elif file_extension == '.msg':
                text = self._extract_msg(file_path)
            else:
                raise ValueError(f"Unsupported file type: {file_extension}")
            
            # Cleanup temp file
            os.unlink(file_path)
            
            return text
            
        except Exception as e:
            logger.error(f"Error loading document from {url}: {str(e)}")
            raise
    
    async def _download_file(self, url: str) -> str:
        """Download file from URL to temporary location"""
        async with aiohttp.ClientSession() as session:
            async with session.get(url) as response:
                if response.status != 200:
                    raise Exception(f"Failed to download file: HTTP {response.status}")
                
                # Create temp file
                file_extension = Path(url).suffix or '.tmp'
                with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as tmp_file:
                    async for chunk in response.content.iter_chunked(8192):
                        tmp_file.write(chunk)
                    return tmp_file.name
    
    def _extract_pdf(self, file_path: str) -> str:
        """Extract text from PDF using PyMuPDF"""
        text_content = []
        
        with fitz.open(file_path) as doc:
            for page_num, page in enumerate(doc):
                text = page.get_text()
                if text.strip():
                    text_content.append(f"[Page {page_num + 1}]\n{text}")
        
        return "\n\n".join(text_content)
    
    def _extract_docx(self, file_path: str) -> str:
        """Extract text from DOCX using python-docx"""
        doc = Document(file_path)
        paragraphs = []
        
        for paragraph in doc.paragraphs:
            if paragraph.text.strip():
                paragraphs.append(paragraph.text)
        
        return "\n\n".join(paragraphs)
    
    def _extract_eml(self, file_path: str) -> str:
        """Extract text from EML email files"""
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            msg = email.message_from_file(f)
        
        text_parts = []
        
        # Extract headers
        text_parts.append(f"From: {msg.get('From', 'Unknown')}")
        text_parts.append(f"To: {msg.get('To', 'Unknown')}")
        text_parts.append(f"Subject: {msg.get('Subject', 'No Subject')}")
        text_parts.append(f"Date: {msg.get('Date', 'Unknown')}")
        text_parts.append("---")
        
        # Extract body
        if msg.is_multipart():
            for part in msg.walk():
                if part.get_content_type() == "text/plain":
                    text_parts.append(part.get_payload(decode=True).decode('utf-8', errors='ignore'))
        else:
            if msg.get_content_type() == "text/plain":
                text_parts.append(msg.get_payload(decode=True).decode('utf-8', errors='ignore'))
        
        return "\n\n".join(text_parts)
    
    def _extract_msg(self, file_path: str) -> str:
        """Extract text from MSG Outlook files"""
        msg = extract_msg.openMsg(file_path)
        
        text_parts = []
        text_parts.append(f"From: {getattr(msg, 'sender', 'Unknown')}")
        text_parts.append(f"To: {getattr(msg, 'to', 'Unknown')}")
        text_parts.append(f"Subject: {getattr(msg, 'subject', 'No Subject')}")
        text_parts.append(f"Date: {getattr(msg, 'date', 'Unknown')}")
        text_parts.append("---")
        
        body = getattr(msg, 'body', '')
        if body:
            text_parts.append(body)
        
        msg.close()
        return "\n\n".join(text_parts)