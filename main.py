def main():
    print("Welcome to Personal Chef!")
    user_input = input("Please enter your ingredients or cooking question: ")

    from src.chef_agent import ChefAgent

    chef_agent = ChefAgent()
    response = chef_agent.call_agent(user_input)
    print(response)


if __name__ == "__main__":
    main()
