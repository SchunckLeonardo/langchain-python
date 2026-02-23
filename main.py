import os

def main():
    key = os.getenv("GEMINI_API_KEY")
    print(key)

if __name__ == "__main__":
    main()