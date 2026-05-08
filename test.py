import wikipedia
results = wikipedia.search("What is quantum computing?", results=2)
print(results)
page = wikipedia.page(results[0])
print(page.content[:500])