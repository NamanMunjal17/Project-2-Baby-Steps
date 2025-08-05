from langchain.agents import initialize_agent, AgentType
from langchain.tools import Tool
from langchain_google_genai import GoogleGenerativeAI
import os
from dotenv import load_dotenv
from utils.tools import scrape_html, scrape_table_html, read_csv
from langchain_experimental.tools.python.tool import PythonAstREPLTool
from langchain_openai import ChatOpenAI

load_dotenv()

os.environ["OPENAI_API_KEY"] = os.getenv("openai-key")
llm = ChatOpenAI(model="gpt-4o")


class PandasREPLTool(PythonAstREPLTool):
    def __init__(self):
        super().__init__()
        self.globals["pd"] = __import__("pandas")  # add pandas as pd
        self.globals["np"] = __import__("numpy")  # add numpy as np
        self.globals["plt"] = __import__("matplotlib.pyplot")
        self.globals["seaborn"] = __import__("seaborn")
        self.globals["sqlite3"] = __import__("sqlite3")
        self.globals["duckdb"] = __import__("duckdb")

t=PandasREPLTool()
t.name = "PythonREPLTool"
t.description = "A tool to run python code. Use this to run code that you want send the code directly without backticks or mentioning language name. Use this to run code that you want to run in python environment. It has access to pandas, numpy, matplotlib, sqlite3 and seaborn libraries. Provide it with full scraped data whenever you use it. Dont use it for basic tasks you can do with reasoning. Use this to scrape SQL tables too. Be very careful while writing python code. Adhere the latest rules of every language. Commit while using sql. Only send the code to the tool no extra lines. Always fetch data from urls mentioned or DBs mentioned or HTML whatever data is there. Dont make random data and simulate you arent a code generator but a full fledged data analyst. Always convert any list, pandas Series, or DataFrame column to a NumPy array before using multi-dimensional indexing or slicing. ONLY PASS np ARRAYS TO plt.plot()"

tools = [
    Tool(
        name="ScrapeTag",
        func=scrape_html,
        description="Scrape a given tag from a URL (EXCEPT TABLES). Example usage scrape_html(tag, url) will scrape all tags. Use url from data provided in message"
    ),
    Tool(
        name="ScrapeTable",
        func=scrape_table_html,
        description="Used to scrape data from tables in html, ONLY WORKS FOR HTML NOT SQL. Example scrape_table_html(url) will scrape all tables. Use url from data provided in message"
    ),
    t,
    Tool(
        name="CSVReader",
        func=read_csv,
        description="Read a CSV file and return its content as a string. Example usage: read_csv(file_name) where file_name is the name of the CSV file in the current directory. Use this to read CSV files from the data provided in the message."
    )
]

agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True
)

c = """
Use the undirected network in `edges.csv`.

Return a JSON object with keys:
- `edge_count`: number
- `highest_degree_node`: string
- `average_degree`: number
- `density`: number
- `shortest_path_alice_eve`: number
- `network_graph`: base64 PNG string under 100kB
- `degree_histogram`: base64 PNG string under 100kB

Answer:
1. How many edges are in the network?
2. Which node has the highest degree?
3. What is the average degree of the network?
4. What is the network density?
5. What is the length of the shortest path between Alice and Eve?
6. Draw the network with nodes labelled and edges shown. Encode as base64 PNG.
7. Plot the degree distribution as a bar chart with green bars. Encode as base64 PNG.
"""

agent.invoke(c)
