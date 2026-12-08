import uvicorn


def main():
    print("=" * 50)
    print("ENTERPRISE AI CUSTOMER INTELLIGENCE & OPERATIONS")
    print("Launching Day 5 Integrated Application")
    print("=" * 50)

    print("\nFrontend: http://127.0.0.1:8000/ui")
    print("API Documentation: http://127.0.0.1:8000/docs")

    uvicorn.run(
        "backend.main:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
    )


if __name__ == "__main__":
    main()