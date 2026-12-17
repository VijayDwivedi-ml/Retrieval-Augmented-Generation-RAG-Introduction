import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

response = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[{"role": "user", "content": "Explain gravity to me like I am ten years old."}]
)
#####################################################
print(response.choices[0].message.content)	#Actual generated answer
print("##################################################################")
print(response.choices[0].message.role)	#Message role, usually assistant
print(response.choices[0].finish_reason)	#Why generation stopped
print(response.choices[0].index)	#Choice index
print(response.model)	#Model used
print(response.usage)	#Token usage information
print(response.id)	#Response identifier
