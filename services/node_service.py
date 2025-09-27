"""
Node service for creating and managing individual graph nodes.
"""

from typing import Dict, Any, Callable, List, Optional
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from ..llms import get_default_llm, get_reasoning_llm, get_creative_llm, get_fast_llm


class NodeService:
    """Service for creating and managing graph nodes."""
    
    def __init__(self):
        self.node_registry: Dict[str, Callable] = {}
        self._register_default_nodes()
    
    def _register_default_nodes(self):
        """Register default node types."""
        self.node_registry.update({
            "chat": self.create_chat_node,
            "reasoning": self.create_reasoning_node,
            "creative": self.create_creative_node,
            "classifier": self.create_classifier_node,
            "summarizer": self.create_summarizer_node,
            "validator": self.create_validator_node
        })
    
    def create_chat_node(
        self, 
        system_prompt: Optional[str] = None,
        model_type: str = "default"
    ) -> Callable:
        """
        Create a basic chat node.
        
        Args:
            system_prompt: Optional system prompt
            model_type: Type of model to use (default, reasoning, creative, fast)
            
        Returns:
            Node function
        """
        llm = self._get_llm_by_type(model_type)
        
        def chat_node(state: Dict[str, Any]) -> Dict[str, Any]:
            messages = state.get("messages", [])
            
            if system_prompt and messages:
                # Insert system message at the beginning if not present
                if not isinstance(messages[0], SystemMessage):
                    messages.insert(0, SystemMessage(content=system_prompt))
            
            if messages:
                response = llm.invoke(messages)
                messages.append(response)
                state["messages"] = messages
            
            return state
        
        return chat_node
    
    def create_reasoning_node(
        self, 
        reasoning_prompt: str = "Think step by step and provide detailed reasoning."
    ) -> Callable:
        """
        Create a reasoning node that uses chain-of-thought prompting.
        
        Args:
            reasoning_prompt: Prompt to encourage reasoning
            
        Returns:
            Node function
        """
        llm = get_reasoning_llm()
        
        def reasoning_node(state: Dict[str, Any]) -> Dict[str, Any]:
            messages = state.get("messages", [])
            
            if messages:
                # Add reasoning instruction
                reasoning_msg = SystemMessage(content=reasoning_prompt)
                enhanced_messages = [reasoning_msg] + messages
                
                response = llm.invoke(enhanced_messages)
                messages.append(response)
                state["messages"] = messages
                state["reasoning_applied"] = True
            
            return state
        
        return reasoning_node
    
    def create_creative_node(
        self, 
        creativity_prompt: str = "Be creative and think outside the box."
    ) -> Callable:
        """
        Create a creative node for generating creative content.
        
        Args:
            creativity_prompt: Prompt to encourage creativity
            
        Returns:
            Node function
        """
        llm = get_creative_llm()
        
        def creative_node(state: Dict[str, Any]) -> Dict[str, Any]:
            messages = state.get("messages", [])
            
            if messages:
                creative_msg = SystemMessage(content=creativity_prompt)
                enhanced_messages = [creative_msg] + messages
                
                response = llm.invoke(enhanced_messages)
                messages.append(response)
                state["messages"] = messages
                state["creativity_applied"] = True
            
            return state
        
        return creative_node
    
    def create_classifier_node(
        self, 
        categories: List[str],
        classification_prompt: Optional[str] = None
    ) -> Callable:
        """
        Create a classification node.
        
        Args:
            categories: List of possible categories
            classification_prompt: Optional custom classification prompt
            
        Returns:
            Node function
        """
        llm = get_fast_llm()
        
        if not classification_prompt:
            categories_str = ", ".join(categories)
            classification_prompt = f"""
            Classify the user's input into one of these categories: {categories_str}
            Respond with only the category name, nothing else.
            """
        
        def classifier_node(state: Dict[str, Any]) -> Dict[str, Any]:
            messages = state.get("messages", [])
            
            if messages:
                # Get the last user message
                last_user_msg = None
                for msg in reversed(messages):
                    if isinstance(msg, HumanMessage):
                        last_user_msg = msg
                        break
                
                if last_user_msg:
                    classification_msgs = [
                        SystemMessage(content=classification_prompt),
                        last_user_msg
                    ]
                    
                    response = llm.invoke(classification_msgs)
                    classification = response.content.strip()
                    
                    state["classification"] = classification
                    state["categories"] = categories
            
            return state
        
        return classifier_node
    
    def create_summarizer_node(
        self, 
        max_length: int = 100,
        summary_style: str = "concise"
    ) -> Callable:
        """
        Create a summarization node.
        
        Args:
            max_length: Maximum length of summary
            summary_style: Style of summary (concise, detailed, bullet_points)
            
        Returns:
            Node function
        """
        llm = get_fast_llm()
        
        def summarizer_node(state: Dict[str, Any]) -> Dict[str, Any]:
            messages = state.get("messages", [])
            
            if messages:
                # Create summary prompt
                summary_prompt = f"""
                Summarize the conversation in a {summary_style} manner.
                Keep it under {max_length} words.
                """
                
                summary_msgs = [
                    SystemMessage(content=summary_prompt)
                ] + messages
                
                response = llm.invoke(summary_msgs)
                state["summary"] = response.content
                state["summary_style"] = summary_style
            
            return state
        
        return summarizer_node
    
    def create_validator_node(
        self, 
        validation_criteria: List[str]
    ) -> Callable:
        """
        Create a validation node.
        
        Args:
            validation_criteria: List of validation criteria
            
        Returns:
            Node function
        """
        llm = get_reasoning_llm()
        
        def validator_node(state: Dict[str, Any]) -> Dict[str, Any]:
            messages = state.get("messages", [])
            
            if messages:
                criteria_str = "\n".join([f"- {criterion}" for criterion in validation_criteria])
                validation_prompt = f"""
                Validate the last AI response against these criteria:
                {criteria_str}
                
                Respond with:
                1. VALID or INVALID
                2. Brief explanation of your decision
                """
                
                validation_msgs = [
                    SystemMessage(content=validation_prompt)
                ] + messages
                
                response = llm.invoke(validation_msgs)
                validation_result = response.content
                
                state["validation_result"] = validation_result
                state["validation_criteria"] = validation_criteria
                state["is_valid"] = "VALID" in validation_result.upper()
            
            return state
        
        return validator_node
    
    def create_custom_node(
        self, 
        prompt_template: str,
        model_type: str = "default",
        output_key: str = "custom_output"
    ) -> Callable:
        """
        Create a custom node with a specific prompt template.
        
        Args:
            prompt_template: Template for the prompt
            model_type: Type of model to use
            output_key: Key to store the output in state
            
        Returns:
            Node function
        """
        llm = self._get_llm_by_type(model_type)
        
        def custom_node(state: Dict[str, Any]) -> Dict[str, Any]:
            messages = state.get("messages", [])
            
            if messages:
                # Format the prompt template with state data
                formatted_prompt = prompt_template.format(**state)
                custom_msg = SystemMessage(content=formatted_prompt)
                
                custom_msgs = [custom_msg] + messages
                response = llm.invoke(custom_msgs)
                
                state[output_key] = response.content
            
            return state
        
        return custom_node
    
    def _get_llm_by_type(self, model_type: str):
        """Get LLM instance by type."""
        llm_map = {
            "default": get_default_llm,
            "reasoning": get_reasoning_llm,
            "creative": get_creative_llm,
            "fast": get_fast_llm
        }
        
        llm_func = llm_map.get(model_type, get_default_llm)
        return llm_func()
    
    def get_node(self, node_type: str, **kwargs) -> Callable:
        """
        Get a node by type with optional parameters.
        
        Args:
            node_type: Type of node to create
            **kwargs: Additional parameters for node creation
            
        Returns:
            Node function
        """
        if node_type not in self.node_registry:
            raise ValueError(f"Unknown node type: {node_type}")
        
        node_creator = self.node_registry[node_type]
        return node_creator(**kwargs)
