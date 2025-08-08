from fastapi import APIRouter
from app.api.v1.endpoints import symptom, prescription


api_router = APIRouter()
api_router.include_router(symptom.router, prefix="/symptoms", tags=["symptoms"])
api_router.include_router(prescription.router, prefix="/prescriptions", tags=["prescriptions"])
