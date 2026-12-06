from sqlalchemy import Column, Integer, String, Boolean
from database import Base


class Employee(Base):
    __tablename__ = "employees"

    id = Column(Integer, primary_key=True, index=True)
    full_name = Column(String(100), nullable=False)
    email = Column(String(150), unique=True, nullable=False)
    department = Column(String(100))
    job_title = Column(String(100))
    is_active = Column(Boolean, default=True)
