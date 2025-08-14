from fastapi import APIRouter
from app.api.v1.endpoints import common, symptom, prescription, graphview


api_router = APIRouter()
api_router.include_router(common.router, prefix="/common", tags=["common"])
api_router.include_router(symptom.router, prefix="/symptoms", tags=["symptoms"])
api_router.include_router(prescription.router, prefix="/prescriptions", tags=["prescriptions"])
api_router.include_router(graphview.router, prefix="/graph", tags=["graph"])
