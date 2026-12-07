
from fastapi import FastAPI

import models
from database import Base, engine

from routes.employees import router as employee_router
from routes.finance import router as finance_router

app = FastAPI(
    title="AI Native ERP",
    description="Backend API for our ERP system",
    version="1.0.0"
)

# Create database tables
Base.metadata.create_all(bind=engine)

app.include_router(employee_router)
app.include_router(finance_router)


@app.get("/")
def home():
    return {
        "message": "AI Native ERP Backend is running!"
    }
