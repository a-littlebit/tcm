from fastapi import APIRouter
from app.api.v1.endpoints import symptom

api_router = APIRouter()
api_router.include_router(symptom.router, prefix="/symptoms", tags=["symptoms"])