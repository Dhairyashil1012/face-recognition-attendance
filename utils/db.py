# utils/db.py
import os
from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker
from datetime import datetime, date
import json

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DB_PATH = os.path.join(BASE_DIR, "attendance.db")
ENGINE = create_engine(f"sqlite:///{DB_PATH}", connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=ENGINE)

Base = declarative_base()

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, unique=True, index=True, nullable=False)
    embedding = Column(Text, nullable=False)  # store as JSON list
    image_path = Column(String, nullable=True) # optional stored capture

class Attendance(Base):
    __tablename__ = "attendance"
    id = Column(Integer, primary_key=True, index=True)
    user_name = Column(String, nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow)

class Admin(Base):
    __tablename__ = "admin"
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, unique=True)
    password_hash = Column(String)

def init_db():
    Base.metadata.create_all(bind=ENGINE)

def get_users():
    session = SessionLocal()
    users = session.query(User).all()
    session.close()
    return users

def add_user(name, embedding, image_path=None):
    session = SessionLocal()
    emb_json = json.dumps(embedding.tolist()) if hasattr(embedding, "tolist") else json.dumps(embedding)
    user = User(name=name, embedding=emb_json, image_path=image_path)
    session.add(user)
    session.commit()
    session.refresh(user)
    session.close()
    return user

def delete_user(name):
    session = SessionLocal()
    session.query(User).filter(User.name == name).delete()
    session.commit()
    session.close()

def add_attendance(name):
    session = SessionLocal()
    # avoid duplicate for same day
    today_start = datetime.combine(date.today(), datetime.min.time())
    exists = session.query(Attendance).filter(Attendance.user_name == name, Attendance.timestamp >= today_start).first()
    if not exists:
        a = Attendance(user_name=name, timestamp=datetime.utcnow())
        session.add(a)
        session.commit()
        session.refresh(a)
    session.close()

def get_attendance():
    session = SessionLocal()
    rows = session.query(Attendance).order_by(Attendance.timestamp.desc()).all()
    session.close()
    return rows

def add_admin(username, password_hash):
    session = SessionLocal()
    admin = Admin(username=username, password_hash=password_hash)
    session.add(admin)
    session.commit()
    session.close()

def get_admin(username):
    session = SessionLocal()
    admin = session.query(Admin).filter(Admin.username == username).first()
    session.close()
    return admin
