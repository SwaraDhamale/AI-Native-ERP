from pydantic import BaseModel, ConfigDict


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
