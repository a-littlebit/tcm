from pydantic import BaseModel
from typing import Generic, TypeVar, Any
from pydantic import BaseModel

T = TypeVar('T')

class ResponseModel(BaseModel, Generic[T]):
    status: int
    message: str
    data: T | None = None

    @classmethod
    def success(cls, data: T | None = None, message: str = "Success"):
        return cls(status=200, message=message, data=data)
    
    @classmethod
    def error(cls, message: str = "Error", status: int = 500):
        return cls(status=status, message=message, data=None)


def success(data: T | None = None, message: str = "Success") -> ResponseModel[T]:
    """
    Helper function to create a success response.
    """
    return ResponseModel.success(data, message)

def error(message: str = "Error", status: int = 500) -> ResponseModel[None]:
    """
    Helper function to create an error response.
    """
    return ResponseModel.error(message, status)