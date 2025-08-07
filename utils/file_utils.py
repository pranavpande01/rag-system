"""
File Utilities for document processing
"""
import os
import mimetypes
from pathlib import Path
from typing import Optional
import hashlib
import tempfile

class FileUtils:
    
    SUPPORTED_EXTENSIONS = {'.pdf', '.docx', '.doc', '.eml', '.msg'}
    
    @staticmethod
    def get_file_type(file_path: str) -> Optional[str]:
        """Detect file type from extension"""
        extension = Path(file_path).suffix.lower()
        if extension in FileUtils.SUPPORTED_EXTENSIONS:
            return extension
        return None
    
    @staticmethod
    def is_supported_file(file_path: str) -> bool:
        """Check if file type is supported"""
        return FileUtils.get_file_type(file_path) is not None
    
    @staticmethod
    def get_file_size(file_path: str) -> int:
        """Get file size in bytes"""
        return os.path.getsize(file_path)
    
    @staticmethod
    def calculate_file_hash(file_path: str) -> str:
        """Calculate MD5 hash of file"""
        hash_md5 = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()
    
    @staticmethod
    def clean_temp_files(temp_dir: Optional[str] = None):
        """Clean up temporary files"""
        if temp_dir and os.path.exists(temp_dir):
            for file in os.listdir(temp_dir):
                file_path = os.path.join(temp_dir, file)
                try:
                    if os.path.isfile(file_path):
                        os.unlink(file_path)
                except Exception as e:
                    print(f"Error deleting {file_path}: {e}")
    
    @staticmethod
    def create_temp_file(suffix: str = '') -> str:
        """Create temporary file and return path"""
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        temp_file.close()
        return temp_file.name
    
    @staticmethod
    def validate_url(url: str) -> bool:
        """Basic URL validation"""
        return url.startswith(('http://', 'https://'))