"""
LLM initialization and configuration module for LangGraph application.
This module handles OpenAI model setup and configuration.
"""

import os
from typing import Optional
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class LLMManager:
    """Manages LLM instances and configurations."""
    
    def __init__(self):
        self.api_key = os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY environment variable is required")
    
    def get_chat_model(
        self, 
        model_name: str = "gpt-4o-mini",
        temperature: float = 0.7,
        max_tokens: Optional[int] = None
    ) -> ChatOpenAI:
        """
        Initialize and return a ChatOpenAI instance.
        
        Args:
            model_name: OpenAI model name (default: gpt-4o-mini)
            temperature: Model temperature for randomness (0-1)
            max_tokens: Maximum tokens in response
            
        Returns:
            ChatOpenAI instance
        """
        return ChatOpenAI(
            model=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            api_key=self.api_key
        )
    
    def get_reasoning_model(self) -> ChatOpenAI:
        """Get a model optimized for reasoning tasks."""
        return self.get_chat_model(
            model_name="gpt-4o",
            temperature=0.1
        )
    
    def get_creative_model(self) -> ChatOpenAI:
        """Get a model optimized for creative tasks."""
        return self.get_chat_model(
            model_name="gpt-4o",
            temperature=0.9
        )
    
    def get_fast_model(self) -> ChatOpenAI:
        """Get a fast model for simple tasks."""
        return self.get_chat_model(
            model_name="gpt-4o-mini",
            temperature=0.3
        )


# Global LLM manager instance
llm_manager = LLMManager()

# Convenience functions for quick access
def get_default_llm() -> ChatOpenAI:
    """Get the default LLM instance."""
    return llm_manager.get_chat_model()

def get_reasoning_llm() -> ChatOpenAI:
    """Get LLM optimized for reasoning."""
    return llm_manager.get_reasoning_model()

def get_creative_llm() -> ChatOpenAI:
    """Get LLM optimized for creativity."""
    return llm_manager.get_creative_model()

def get_fast_llm() -> ChatOpenAI:
    """Get fast LLM for simple tasks."""
    return llm_manager.get_fast_model()
