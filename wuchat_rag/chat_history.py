"""Conversation history management for multi-turn conversations.

Provides in-memory storage for conversation history with session management.
Can be extended to use persistent storage (database) in the future.
"""

import logging
import time
import uuid
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from collections import defaultdict

logger = logging.getLogger(__name__)


@dataclass
class ChatMessage:
    """A single message in a conversation."""
    role: str  # "user" or "assistant"
    content: str
    timestamp: float = field(default_factory=time.time)
    sources: Optional[List[Dict]] = None  # Sources used for assistant messages


@dataclass
class Conversation:
    """A conversation session with multiple messages."""
    session_id: str
    user_id: Optional[str]
    messages: List[ChatMessage] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    
    def add_message(self, role: str, content: str, sources: Optional[List[Dict]] = None):
        """Add a message to the conversation."""
        message = ChatMessage(role=role, content=content, sources=sources)
        self.messages.append(message)
        self.updated_at = time.time()
        return message
    
    def get_recent_messages(self, max_messages: int = 10) -> List[ChatMessage]:
        """Get the most recent messages from the conversation."""
        return self.messages[-max_messages:] if self.messages else []
    
    def get_conversation_context(self, max_turns: int = 5) -> str:
        """Get conversation context as a formatted string for the LLM.
        
        Args:
            max_turns: Maximum number of recent turns to include (each turn = user + assistant)
            
        Returns:
            Formatted conversation history string
        """
        if not self.messages:
            return ""
        
        # Get recent messages (last max_turns * 2 messages, since each turn has user + assistant)
        recent_messages = self.get_recent_messages(max_messages=max_turns * 2)
        
        context_parts = []
        for msg in recent_messages:
            if msg.role == "user":
                context_parts.append(f"User: {msg.content}")
            elif msg.role == "assistant":
                context_parts.append(f"Assistant: {msg.content}")
        
        return "\n".join(context_parts)
    
    def get_messages_array(self, max_messages: int = 20) -> List[Dict[str, str]]:
        """Get conversation history as message array format (OpenWebUI style).
        
        Args:
            max_messages: Maximum number of messages to include
            
        Returns:
            List of message dictionaries with 'role' and 'content' keys
        """
        if not self.messages:
            return []
        
        # Get recent messages
        recent_messages = self.get_recent_messages(max_messages=max_messages)
        
        # Convert to OpenWebUI format: [{"role": "user", "content": "..."}, ...]
        messages = []
        for msg in recent_messages:
            messages.append({
                "role": msg.role,
                "content": msg.content
            })
        
        return messages


class ChatHistoryManager:
    """Manages conversation history for multiple conversations."""
    
    def __init__(self, max_conversations: int = 1000, max_messages_per_conversation: int = 100):
        """Initialize chat history manager.
        
        Args:
            max_conversations: Maximum number of conversations to keep in memory
            max_messages_per_conversation: Maximum messages per conversation before cleanup
        """
        self.conversations: Dict[str, Conversation] = {}
        self.user_sessions: Dict[str, List[str]] = defaultdict(list)  # user_id -> [session_ids]
        self.max_conversations = max_conversations
        self.max_messages_per_conversation = max_messages_per_conversation
    
    def create_session(self, user_id: Optional[str] = None, session_id: Optional[str] = None) -> str:
        """Create a new conversation session.
        
        Args:
            user_id: Optional user identifier
            session_id: Optional custom session ID (otherwise generates UUID)
            
        Returns:
            Session ID
        """
        if session_id is None:
            session_id = str(uuid.uuid4())
        
        if session_id in self.conversations:
            logger.warning(f"Session {session_id} already exists, returning existing session")
            return session_id
        
        # Clean up old conversations if we're at the limit
        if len(self.conversations) >= self.max_conversations:
            self._cleanup_old_conversations()
        
        conversation = Conversation(session_id=session_id, user_id=user_id)
        self.conversations[session_id] = conversation
        
        if user_id:
            self.user_sessions[user_id].append(session_id)
        
        logger.info(f"Created new conversation session: {session_id} (user: {user_id})")
        return session_id
    
    def get_session(self, session_id: str) -> Optional[Conversation]:
        """Get a conversation session by ID.
        
        Args:
            session_id: Session identifier
            
        Returns:
            Conversation object or None if not found
        """
        return self.conversations.get(session_id)
    
    def get_or_create_session(self, session_id: Optional[str] = None, user_id: Optional[str] = None) -> Conversation:
        """Get existing session or create a new one.
        
        Args:
            session_id: Optional session ID (creates new if not provided or not found)
            user_id: Optional user identifier
            
        Returns:
            Conversation object
        """
        if session_id and session_id in self.conversations:
            return self.conversations[session_id]
        
        new_session_id = self.create_session(user_id=user_id, session_id=session_id)
        return self.conversations[new_session_id]
    
    def add_message(self, session_id: str, role: str, content: str, sources: Optional[List[Dict]] = None) -> ChatMessage:
        """Add a message to a conversation.
        
        Args:
            session_id: Session identifier
            role: Message role ("user" or "assistant")
            content: Message content
            sources: Optional sources for assistant messages
            
        Returns:
            Created ChatMessage object
            
        Raises:
            ValueError: If session not found
        """
        conversation = self.conversations.get(session_id)
        if not conversation:
            raise ValueError(f"Session {session_id} not found")
        
        # Clean up old messages if conversation is too long
        if len(conversation.messages) >= self.max_messages_per_conversation:
            # Keep only the most recent messages
            keep_count = self.max_messages_per_conversation // 2
            conversation.messages = conversation.messages[-keep_count:]
            logger.info(f"Cleaned up old messages from session {session_id}")
        
        return conversation.add_message(role=role, content=content, sources=sources)
    
    def get_conversation_history(self, session_id: str, max_turns: int = 5) -> str:
        """Get formatted conversation history for a session.
        
        Args:
            session_id: Session identifier
            max_turns: Maximum number of recent turns to include
            
        Returns:
            Formatted conversation history string
        """
        conversation = self.conversations.get(session_id)
        if not conversation:
            return ""
        
        return conversation.get_conversation_context(max_turns=max_turns)
    
    def get_messages(self, session_id: str, limit: Optional[int] = None) -> List[ChatMessage]:
        """Get messages from a conversation.
        
        Args:
            session_id: Session identifier
            limit: Optional limit on number of messages to return
            
        Returns:
            List of ChatMessage objects
        """
        conversation = self.conversations.get(session_id)
        if not conversation:
            return []
        
        messages = conversation.messages
        if limit:
            return messages[-limit:]
        return messages
    
    def get_messages_array(self, session_id: str, max_messages: int = 20) -> List[Dict[str, str]]:
        """Get conversation history as message array format (OpenWebUI style).
        
        Args:
            session_id: Session identifier
            max_messages: Maximum number of messages to include
            
        Returns:
            List of message dictionaries with 'role' and 'content' keys
        """
        conversation = self.conversations.get(session_id)
        if not conversation:
            return []
        
        # Get recent messages
        messages = conversation.messages[-max_messages:] if len(conversation.messages) > max_messages else conversation.messages
        
        # Convert to OpenWebUI format: [{"role": "user", "content": "..."}, ...]
        messages_array = []
        for msg in messages:
            messages_array.append({
                "role": msg.role,
                "content": msg.content
            })
        
        return messages_array
    
    def clear_session(self, session_id: str) -> bool:
        """Clear all messages from a session.
        
        Args:
            session_id: Session identifier
            
        Returns:
            True if session was cleared, False if not found
        """
        conversation = self.conversations.get(session_id)
        if not conversation:
            return False
        
        conversation.messages.clear()
        conversation.updated_at = time.time()
        logger.info(f"Cleared messages from session {session_id}")
        return True
    
    def delete_session(self, session_id: str) -> bool:
        """Delete a conversation session.
        
        Args:
            session_id: Session identifier
            
        Returns:
            True if session was deleted, False if not found
        """
        conversation = self.conversations.get(session_id)
        if not conversation:
            return False
        
        # Remove from user sessions mapping
        if conversation.user_id:
            user_sessions = self.user_sessions.get(conversation.user_id, [])
            if session_id in user_sessions:
                user_sessions.remove(session_id)
        
        del self.conversations[session_id]
        logger.info(f"Deleted session {session_id}")
        return True
    
    def get_user_sessions(self, user_id: str) -> List[str]:
        """Get all session IDs for a user.
        
        Args:
            user_id: User identifier
            
        Returns:
            List of session IDs
        """
        return self.user_sessions.get(user_id, [])
    
    def _cleanup_old_conversations(self):
        """Remove oldest conversations when at limit."""
        if len(self.conversations) < self.max_conversations:
            return
        
        # Sort by updated_at timestamp and remove oldest
        sorted_sessions = sorted(
            self.conversations.items(),
            key=lambda x: x[1].updated_at
        )
        
        # Remove oldest 10% of conversations
        remove_count = max(1, len(sorted_sessions) // 10)
        for session_id, _ in sorted_sessions[:remove_count]:
            self.delete_session(session_id)
        
        logger.info(f"Cleaned up {remove_count} old conversations")


# Global instance
_conversation_history_manager: Optional[ChatHistoryManager] = None


def get_chat_history_manager() -> ChatHistoryManager:
    """Get the global conversation history manager instance."""
    global _conversation_history_manager
    if _conversation_history_manager is None:
        _conversation_history_manager = ChatHistoryManager()
    return _conversation_history_manager

