from __future__ import annotations

import json
from datetime import datetime
from typing import List, Optional, Dict, Any
from sqlalchemy.orm import Session
from database.models import User, Conversation, Message, Blog, BlogVersion
from database.connection import get_db_session, init_db

# Ensure tables exist on import
init_db()

class DatabaseService:
    @staticmethod
    def get_or_create_default_user(username: str = "default_user") -> User:
        db: Session = get_db_session()
        try:
            user = db.query(User).filter(User.username == username).first()
            if not user:
                user = User(username=username)
                db.add(user)
                db.commit()
                db.refresh(user)
            return user
        finally:
            db.close()

    @staticmethod
    def create_conversation(user_id: str, title: str = "New Conversation") -> Conversation:
        db: Session = get_db_session()
        try:
            conv = Conversation(user_id=user_id, title=title)
            db.add(conv)
            db.commit()
            db.refresh(conv)
            return conv
        finally:
            db.close()

    @staticmethod
    def list_conversations(user_id: str) -> List[Conversation]:
        db: Session = get_db_session()
        try:
            return db.query(Conversation).filter(Conversation.user_id == user_id).order_by(Conversation.updated_at.desc()).all()
        finally:
            db.close()

    @staticmethod
    def get_conversation(conversation_id: str) -> Optional[Conversation]:
        db: Session = get_db_session()
        try:
            return db.query(Conversation).filter(Conversation.id == conversation_id).first()
        finally:
            db.close()

    @staticmethod
    def update_conversation_title(conversation_id: str, new_title: str):
        db: Session = get_db_session()
        try:
            conv = db.query(Conversation).filter(Conversation.id == conversation_id).first()
            if conv:
                conv.title = new_title.strip()
                conv.updated_at = datetime.utcnow()
                db.commit()
        finally:
            db.close()

    @staticmethod
    def delete_conversation(conversation_id: str):
        db: Session = get_db_session()
        try:
            conv = db.query(Conversation).filter(Conversation.id == conversation_id).first()
            if conv:
                db.delete(conv)
                db.commit()
        finally:
            db.close()

    @staticmethod
    def add_message(conversation_id: str, role: str, content: str) -> Message:
        db: Session = get_db_session()
        try:
            msg = Message(conversation_id=conversation_id, role=role, content=content)
            db.add(msg)
            conv = db.query(Conversation).filter(Conversation.id == conversation_id).first()
            if conv:
                conv.updated_at = datetime.utcnow()
            db.commit()
            db.refresh(msg)
            return msg
        finally:
            db.close()

    @staticmethod
    def get_messages(conversation_id: str) -> List[Message]:
        db: Session = get_db_session()
        try:
            return db.query(Message).filter(Message.conversation_id == conversation_id).order_by(Message.created_at.asc()).all()
        finally:
            db.close()

    @staticmethod
    def save_blog_run(
        conversation_id: str,
        topic: str,
        title: str,
        content: str,
        plan_dict: Optional[Dict[str, Any]] = None,
        evidence_list: Optional[List[Dict[str, Any]]] = None,
        image_specs: Optional[List[Dict[str, Any]]] = None,
        blog_kind: str = "explainer",
        change_description: str = "Initial generation",
    ) -> BlogVersion:
        db: Session = get_db_session()
        try:
            # Auto-update conversation title based on topic if title is default
            conv = db.query(Conversation).filter(Conversation.id == conversation_id).first()
            if conv and (conv.title in ("New Conversation", "New Blog Conversation") or len(conv.title) < 5):
                auto_title = title if title and len(title) > 3 else topic
                conv.title = auto_title[:50].strip()

            blog = db.query(Blog).filter(Blog.conversation_id == conversation_id).order_by(Blog.created_at.desc()).first()
            effective_topic = topic or title or "Technical Blog"
            if not blog:
                blog = Blog(
                    conversation_id=conversation_id,
                    title=title,
                    topic=effective_topic,
                    blog_kind=blog_kind,
                )
                db.add(blog)
                db.flush()
            else:
                blog.title = title
                blog.topic = effective_topic
                blog.blog_kind = blog_kind

            latest_version = db.query(BlogVersion).filter(BlogVersion.blog_id == blog.id).order_by(BlogVersion.version_number.desc()).first()
            next_ver = (latest_version.version_number + 1) if latest_version else 1

            version = BlogVersion(
                blog_id=blog.id,
                version_number=next_ver,
                content=content,
                plan_json=json.dumps(plan_dict, default=str) if plan_dict else None,
                evidence_json=json.dumps(evidence_list, default=str) if evidence_list else None,
                image_specs_json=json.dumps(image_specs, default=str) if image_specs else None,
                change_description=change_description,
            )
            db.add(version)
            db.commit()
            db.refresh(version)
            return version
        finally:
            db.close()

    @staticmethod
    def get_latest_blog_version(conversation_id: str) -> Optional[BlogVersion]:
        db: Session = get_db_session()
        try:
            blog = db.query(Blog).filter(Blog.conversation_id == conversation_id).first()
            if not blog:
                return None
            return db.query(BlogVersion).filter(BlogVersion.blog_id == blog.id).order_by(BlogVersion.version_number.desc()).first()
        finally:
            db.close()

    @staticmethod
    def get_blog_versions_for_conversation(conversation_id: str) -> List[BlogVersion]:
        db: Session = get_db_session()
        try:
            blog = db.query(Blog).filter(Blog.conversation_id == conversation_id).first()
            if not blog:
                return []
            return db.query(BlogVersion).filter(BlogVersion.blog_id == blog.id).order_by(BlogVersion.version_number.asc()).all()
        finally:
            db.close()
