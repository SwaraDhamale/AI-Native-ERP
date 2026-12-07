
from datetime import date
from pydantic import BaseModel, ConfigDict


# Employee Schemas

class EmployeeCreate(BaseModel):
    full_name: str
    email: str
    department: str | None = None
    job_title: str | None = None


class EmployeeResponse(BaseModel):
    id: int
    full_name: str
    email: str
    department: str | None = None
    job_title: str | None = None
    is_active: bool

    model_config = ConfigDict(from_attributes=True)


# Finance Schemas

class FinanceCreate(BaseModel):
    transaction_type: str
    category: str
    amount: float
    description: str | None = None
    transaction_date: date


class FinanceResponse(BaseModel):
    id: int
    transaction_type: str
    category: str
    amount: float
    description: str | None = None
    transaction_date: date

    model_config = ConfigDict(from_attributes=True)

