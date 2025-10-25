from gpt4all import GPT4All

model = GPT4All("Phi-3-mini-4k-instruct-q4.gguf", model_path="models")

with model.chat_session():

    # prompt = "Write a SQL query to find top 5 customers by purchase amount from 'orders' table."
    prompt = "Write a SQL query to find customers with mobilenumber = 9900889087"
    response = model.generate(prompt=prompt, max_tokens=200, temp=0.2)
    print(response)

