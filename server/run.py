import uvicorn
import argparse
from app.core.config import settings


def main():
    parser = argparse.ArgumentParser(description='TCM Symptom API Server')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Host to bind')
    parser.add_argument('--port', type=int, default=8000, help='Port to listen')
    parser.add_argument('--reload', action='store_true', default=settings.DEBUG, help='Enable auto-reload')
    args = parser.parse_args()

    uvicorn.run(
        'app.main:app',
        host=args.host,
        port=args.port,
        reload=args.reload,
        workers=1 if args.reload else None
    )


if __name__ == '__main__':
    main()