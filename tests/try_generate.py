import json
from retrieval import Retriever
from generate import answer

r = Retriever("A3")
for q in ["Dukaan wale ne expired samaan bech diya, ab customer kya kar sakta hai?",
          "What is the time limit for filing a consumer complaint?",
          "How do I get my money back from a flight cancellation under DGCA rules?",
          "Lawyer ki fees kitni hogi?"]:
    print("\nQ:", q)
    print(json.dumps(answer(q, r), indent=1, ensure_ascii=False))