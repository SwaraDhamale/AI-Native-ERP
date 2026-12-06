from fastapi import FastAPI
from routes.employees import router as employee_router

app = FastAPI(
    title="AI Native ERP",
    description="Backend API for our ERP system",
    version="1.0.0"
)

app.include_router(employee_router)


@app.get("/")
def home():
    return {
        "message": "AI Native ERP Backend is running!"
    }
