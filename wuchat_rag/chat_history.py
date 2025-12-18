"""Conversation history management for multi-turn conversations.

Supports both in-memory and SQLite persistent storage for conversation history.
Configure storage type via WUCHAT_CHAT_STORAGE_TYPE environment variable:
- "memory": In-memory storage (lost on restart)
- "sqlite": SQLite database (persistent across restarts)
"""

import logging
import sqlite3
import json
import time
import uuid
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from collections import defaultdict
from pathlib import Path

from .config import settings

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


class SQLiteStorageBackend:
    """SQLite-based persistent storage backend for chat history."""
    
    def __init__(self, db_path: Path, max_conversations: int = 10000, max_messages_per_conversation: int = 500):
        """Initialize SQLite storage backend.
        
        Args:
            db_path: Path to SQLite database file
            max_conversations: Maximum number of conversations to keep
            max_messages_per_conversation: Maximum messages per conversation before cleanup
        """
        self.db_path = db_path
        self.max_conversations = max_conversations
        self.max_messages_per_conversation = max_messages_per_conversation
        self._init_database()
    
    def _get_connection(self) -> sqlite3.Connection:
        """Get a database connection."""
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row  # Enable column access by name
        return conn
    
    def _init_database(self):
        """Initialize database tables if they don't exist."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            
            # Create conversations table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS conversations (
                    session_id TEXT PRIMARY KEY,
                    user_id TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
            """)
            
            # Create messages table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    sources TEXT,
                    timestamp REAL NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES conversations(session_id) ON DELETE CASCADE
                )
            """)
            
            # Create indexes for better query performance
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_messages_session_id 
                ON messages(session_id)
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_messages_timestamp 
                ON messages(session_id, timestamp)
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_conversations_user_id 
                ON conversations(user_id)
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_conversations_updated_at 
                ON conversations(updated_at)
            """)
            
            conn.commit()
            logger.info(f"Initialized SQLite database at {self.db_path}")
        except Exception as e:
            logger.error(f"Failed to initialize database: {e}")
            raise
        finally:
            conn.close()
    
    def create_session(self, user_id: Optional[str] = None, session_id: Optional[str] = None) -> str:
        """Create a new conversation session."""
        if session_id is None:
            session_id = str(uuid.uuid4())
        
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            
            # Check if session already exists
            cursor.execute("SELECT session_id FROM conversations WHERE session_id = ?", (session_id,))
            if cursor.fetchone():
                logger.warning(f"Session {session_id} already exists, returning existing session")
                return session_id
            
            # Clean up old conversations if needed
            self._cleanup_old_conversations(conn)
            
            # Create new session
            now = time.time()
            cursor.execute("""
                INSERT INTO conversations (session_id, user_id, created_at, updated_at)
                VALUES (?, ?, ?, ?)
            """, (session_id, user_id, now, now))
            
            conn.commit()
            logger.info(f"Created new conversation session: {session_id} (user: {user_id})")
            return session_id
        except Exception as e:
            conn.rollback()
            logger.error(f"Failed to create session: {e}")
            raise
        finally:
            conn.close()
    
    def get_session(self, session_id: str) -> Optional[Conversation]:
        """Get a conversation session by ID."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            
            # Get conversation metadata
            cursor.execute("""
                SELECT session_id, user_id, created_at, updated_at
                FROM conversations
                WHERE session_id = ?
            """, (session_id,))
            
            row = cursor.fetchone()
            if not row:
                return None
            
            # Get messages
            messages = self._get_messages_for_session(conn, session_id)
            
            conversation = Conversation(
                session_id=row["session_id"],
                user_id=row["user_id"],
                messages=messages,
                created_at=row["created_at"],
                updated_at=row["updated_at"]
            )
            
            return conversation
        finally:
            conn.close()
    
    def _get_messages_for_session(self, conn: sqlite3.Connection, session_id: str) -> List[ChatMessage]:
        """Get all messages for a session."""
        cursor = conn.cursor()
        cursor.execute("""
            SELECT role, content, sources, timestamp
            FROM messages
            WHERE session_id = ?
            ORDER BY timestamp ASC
        """, (session_id,))
        
        messages = []
        for row in cursor.fetchall():
            sources = None
            if row["sources"]:
                try:
                    sources = json.loads(row["sources"])
                except json.JSONDecodeError:
                    logger.warning(f"Failed to parse sources JSON for message in session {session_id}")
            
            messages.append(ChatMessage(
                role=row["role"],
                content=row["content"],
                timestamp=row["timestamp"],
                sources=sources
            ))
        
        return messages
    
    def add_message(self, session_id: str, role: str, content: str, sources: Optional[List[Dict]] = None) -> ChatMessage:
        """Add a message to a conversation."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            
            # Check if session exists
            cursor.execute("SELECT session_id FROM conversations WHERE session_id = ?", (session_id,))
            if not cursor.fetchone():
                raise ValueError(f"Session {session_id} not found")
            
            # Check message count and cleanup if needed
            cursor.execute("SELECT COUNT(*) FROM messages WHERE session_id = ?", (session_id,))
            message_count = cursor.fetchone()[0]
            
            if message_count >= self.max_messages_per_conversation:
                # Keep only the most recent messages
                keep_count = self.max_messages_per_conversation // 2
                cursor.execute("""
                    DELETE FROM messages
                    WHERE session_id = ? AND id NOT IN (
                        SELECT id FROM messages
                        WHERE session_id = ?
                        ORDER BY timestamp DESC
                        LIMIT ?
                    )
                """, (session_id, session_id, keep_count))
                logger.info(f"Cleaned up old messages from session {session_id}")
            
            # Insert message
            sources_json = json.dumps(sources) if sources else None
            timestamp = time.time()
            
            cursor.execute("""
                INSERT INTO messages (session_id, role, content, sources, timestamp)
                VALUES (?, ?, ?, ?, ?)
            """, (session_id, role, content, sources_json, timestamp))
            
            # Update conversation updated_at
            cursor.execute("""
                UPDATE conversations
                SET updated_at = ?
                WHERE session_id = ?
            """, (timestamp, session_id))
            
            conn.commit()
            
            message = ChatMessage(role=role, content=content, timestamp=timestamp, sources=sources)
            return message
        except Exception as e:
            conn.rollback()
            logger.error(f"Failed to add message: {e}")
            raise
        finally:
            conn.close()
    
    def get_conversation_history(self, session_id: str, max_turns: int = 5) -> str:
        """Get formatted conversation history for a session."""
        conversation = self.get_session(session_id)
        if not conversation:
            return ""
        
        return conversation.get_conversation_context(max_turns=max_turns)
    
    def get_messages_array(self, session_id: str, max_messages: int = 20) -> List[Dict[str, str]]:
        """Get conversation history as message array format (OpenWebUI style)."""
        conversation = self.get_session(session_id)
        if not conversation:
            return []
        
        return conversation.get_messages_array(max_messages=max_messages)
    
    def clear_session(self, session_id: str) -> bool:
        """Clear all messages from a session."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            
            cursor.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            cursor.execute("""
                UPDATE conversations
                SET updated_at = ?
                WHERE session_id = ?
            """, (time.time(), session_id))
            
            conn.commit()
            
            deleted = cursor.rowcount > 0
            if deleted:
                logger.info(f"Cleared messages from session {session_id}")
            return deleted
        except Exception as e:
            conn.rollback()
            logger.error(f"Failed to clear session: {e}")
            return False
        finally:
            conn.close()
    
    def delete_session(self, session_id: str) -> bool:
        """Delete a conversation session."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            
            # Delete messages (CASCADE should handle this, but explicit is safer)
            cursor.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            # Delete conversation
            cursor.execute("DELETE FROM conversations WHERE session_id = ?", (session_id,))
            
            conn.commit()
            
            deleted = cursor.rowcount > 0
            if deleted:
                logger.info(f"Deleted session {session_id}")
            return deleted
        except Exception as e:
            conn.rollback()
            logger.error(f"Failed to delete session: {e}")
            return False
        finally:
            conn.close()
    
    def get_user_sessions(self, user_id: str) -> List[str]:
        """Get all session IDs for a user."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT session_id FROM conversations WHERE user_id = ?", (user_id,))
            return [row["session_id"] for row in cursor.fetchall()]
        finally:
            conn.close()
    
    def _cleanup_old_conversations(self, conn: Optional[sqlite3.Connection] = None):
        """Remove oldest conversations when at limit."""
        if conn is None:
            conn = self._get_connection()
            should_close = True
        else:
            should_close = False
        
        try:
            cursor = conn.cursor()
            
            # Count total conversations
            cursor.execute("SELECT COUNT(*) FROM conversations")
            count = cursor.fetchone()[0]
            
            if count < self.max_conversations:
                return
            
            # Get oldest conversations
            remove_count = max(1, count // 10)  # Remove oldest 10%
            cursor.execute("""
                SELECT session_id
                FROM conversations
                ORDER BY updated_at ASC
                LIMIT ?
            """, (remove_count,))
            
            session_ids_to_delete = [row["session_id"] for row in cursor.fetchall()]
            
            # Delete sessions directly in database (more efficient than calling delete_session)
            for session_id in session_ids_to_delete:
                cursor.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
                cursor.execute("DELETE FROM conversations WHERE session_id = ?", (session_id,))
            
            conn.commit()
            logger.info(f"Cleaned up {len(session_ids_to_delete)} old conversations")
        except Exception as e:
            if conn:
                conn.rollback()
            logger.error(f"Failed to cleanup old conversations: {e}")
        finally:
            if should_close:
                conn.close()


class InMemoryStorageBackend:
    """In-memory storage backend for chat history (for backward compatibility)."""
    
    def __init__(self, max_conversations: int = 1000, max_messages_per_conversation: int = 100):
        """Initialize in-memory storage backend."""
        self.conversations: Dict[str, Conversation] = {}
        self.user_sessions: Dict[str, List[str]] = defaultdict(list)
        self.max_conversations = max_conversations
        self.max_messages_per_conversation = max_messages_per_conversation
    
    def create_session(self, user_id: Optional[str] = None, session_id: Optional[str] = None) -> str:
        """Create a new conversation session."""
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
        """Get a conversation session by ID."""
        return self.conversations.get(session_id)
    
    def add_message(self, session_id: str, role: str, content: str, sources: Optional[List[Dict]] = None) -> ChatMessage:
        """Add a message to a conversation."""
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
        """Get formatted conversation history for a session."""
        conversation = self.conversations.get(session_id)
        if not conversation:
            return ""
        
        return conversation.get_conversation_context(max_turns=max_turns)
    
    def get_messages_array(self, session_id: str, max_messages: int = 20) -> List[Dict[str, str]]:
        """Get conversation history as message array format (OpenWebUI style)."""
        conversation = self.conversations.get(session_id)
        if not conversation:
            return []
        
        messages = conversation.messages[-max_messages:] if len(conversation.messages) > max_messages else conversation.messages
        
        messages_array = []
        for msg in messages:
            messages_array.append({
                "role": msg.role,
                "content": msg.content
            })
        
        return messages_array
    
    def clear_session(self, session_id: str) -> bool:
        """Clear all messages from a session."""
        conversation = self.conversations.get(session_id)
        if not conversation:
            return False
        
        conversation.messages.clear()
        conversation.updated_at = time.time()
        logger.info(f"Cleared messages from session {session_id}")
        return True
    
    def delete_session(self, session_id: str) -> bool:
        """Delete a conversation session."""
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
        """Get all session IDs for a user."""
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


class ChatHistoryManager:
    """Manages conversation history with configurable storage backend."""
    
    def __init__(self, storage_type: Optional[str] = None, **kwargs):
        """Initialize chat history manager.
        
        Args:
            storage_type: "memory" or "sqlite" (defaults to settings.CHAT_STORAGE_TYPE)
            **kwargs: Additional arguments passed to storage backend
        """
        if storage_type is None:
            storage_type = settings.CHAT_STORAGE_TYPE
        
        if storage_type == "sqlite":
            db_path = kwargs.get("db_path", settings.CHAT_DB_PATH)
            max_conversations = kwargs.get("max_conversations", settings.CHAT_MAX_CONVERSATIONS)
            max_messages = kwargs.get("max_messages_per_conversation", settings.CHAT_MAX_MESSAGES_PER_CONVERSATION)
            self.backend = SQLiteStorageBackend(
                db_path=db_path,
                max_conversations=max_conversations,
                max_messages_per_conversation=max_messages
            )
            logger.info(f"Using SQLite storage backend: {db_path}")
        elif storage_type == "memory":
            max_conversations = kwargs.get("max_conversations", 1000)
            max_messages = kwargs.get("max_messages_per_conversation", 100)
            self.backend = InMemoryStorageBackend(
                max_conversations=max_conversations,
                max_messages_per_conversation=max_messages
            )
            logger.info("Using in-memory storage backend")
        else:
            raise ValueError(f"Unknown storage type: {storage_type}. Supported: 'memory', 'sqlite'")
    
    def create_session(self, user_id: Optional[str] = None, session_id: Optional[str] = None) -> str:
        """Create a new conversation session."""
        return self.backend.create_session(user_id=user_id, session_id=session_id)
    
    def get_session(self, session_id: str) -> Optional[Conversation]:
        """Get a conversation session by ID."""
        return self.backend.get_session(session_id)
    
    def get_or_create_session(self, session_id: Optional[str] = None, user_id: Optional[str] = None) -> Conversation:
        """Get existing session or create a new one."""
        if session_id:
            session = self.backend.get_session(session_id)
            if session:
                return session
        
        new_session_id = self.backend.create_session(user_id=user_id, session_id=session_id)
        return self.backend.get_session(new_session_id)
    
    def add_message(self, session_id: str, role: str, content: str, sources: Optional[List[Dict]] = None) -> ChatMessage:
        """Add a message to a conversation."""
        return self.backend.add_message(session_id=session_id, role=role, content=content, sources=sources)
    
    def get_conversation_history(self, session_id: str, max_turns: int = 5) -> str:
        """Get formatted conversation history for a session."""
        return self.backend.get_conversation_history(session_id=session_id, max_turns=max_turns)
    
    def get_messages(self, session_id: str, limit: Optional[int] = None) -> List[ChatMessage]:
        """Get messages from a conversation."""
        conversation = self.backend.get_session(session_id)
        if not conversation:
            return []
        
        messages = conversation.messages
        if limit:
            return messages[-limit:]
        return messages
    
    def get_messages_array(self, session_id: str, max_messages: int = 20) -> List[Dict[str, str]]:
        """Get conversation history as message array format (OpenWebUI style)."""
        return self.backend.get_messages_array(session_id=session_id, max_messages=max_messages)
    
    def clear_session(self, session_id: str) -> bool:
        """Clear all messages from a session."""
        return self.backend.clear_session(session_id=session_id)
    
    def delete_session(self, session_id: str) -> bool:
        """Delete a conversation session."""
        return self.backend.delete_session(session_id=session_id)
    
    def get_user_sessions(self, user_id: str) -> List[str]:
        """Get all session IDs for a user."""
        return self.backend.get_user_sessions(user_id=user_id)


# Global instance
_conversation_history_manager: Optional[ChatHistoryManager] = None


def get_chat_history_manager() -> ChatHistoryManager:
    """Get the global conversation history manager instance."""
    global _conversation_history_manager
    if _conversation_history_manager is None:
        _conversation_history_manager = ChatHistoryManager()
    return _conversation_history_manager
