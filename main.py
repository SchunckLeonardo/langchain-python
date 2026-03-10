from agents.e_commerce_agent import run_agent


def main():
    result = run_agent("What is the price of a smartphone after applying a gold discount")
    print(result)

if __name__ == "__main__":
    main()