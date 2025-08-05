from bs4 import BeautifulSoup
import requests
import re
import sys
import io
import os


def scrape_html(tag: str,url: str)->str:
    """
    Scrape the HTML content of a given tag from a URL.
    """
    response = requests.get(url)
    soup = BeautifulSoup(response.content, 'html.parser')
    
    elements = soup.find_all(tag)
    
    return ' '.join([element.get_text() for element in elements])

def scrape_table_html(url: str, max_tokens: int = 30000) -> str:
    """
    Scrape relevant HTML tables from a URL, optimized for LLM/ReAct agent usage.
    Only tables with meaningful data (at least 2 rows and 2 columns) are included.
    Token budget is respected to avoid overflows.
    """
    response = requests.get(url)
    soup = BeautifulSoup(response.content, 'html.parser')
    tables = soup.find_all("table")
    table_strings = []
    total_tokens = 0

    def count_tokens(text):
        # Approximate token count: 1 token ≈ 4 chars (for English text)
        return max(1, len(text) // 4)

    for table in tables:
        # Filter out tables that are too small to be useful
        rows = table.find_all('tr')
        if len(rows) < 2:
            continue
        first_row_cells = rows[0].find_all(['th', 'td'])
        if len(first_row_cells) < 2:
            continue

        row_strings = []
        for row in rows:
            cells = row.find_all(['th', 'td'])
            cell_text = []
            for cell in cells:
                # Remove footnotes, links, and superscripts
                for tag in cell.find_all(['sup', 'a']):
                    tag.decompose()
                text = cell.get_text(separator=' ', strip=True)
                text = re.sub(r'\[\w+\]', '', text)
                text = re.sub(r'\s+', ' ', text).strip()
                if text:
                    cell_text.append(text)
            if cell_text:
                row_text = ' | '.join(cell_text)
                row_tokens = count_tokens(row_text)
                if total_tokens + row_tokens > max_tokens:
                    break
                row_strings.append(row_text)
                total_tokens += row_tokens
        if row_strings:
            table_text = '\n'.join(row_strings)
            table_tokens = count_tokens(table_text)
            if total_tokens + table_tokens > max_tokens:
                break
            table_strings.append(table_text)
            total_tokens += table_tokens
        if total_tokens >= max_tokens:
            break

    if not table_strings:
        return "No relevant tables found or token budget exceeded."
    return '\n\n---\n\n'.join(table_strings)

def read_csv(file_name: str) -> str:
    """
    Read a CSV file and return its content as a string.
    """
    try:
        with open(os.getcwd()+"/"+file_name, 'r') as file:
            return file.read()
    except FileNotFoundError:
        return f"File {file_name} not found."
    except Exception as e:
        return f"An error occurred while reading the file: {str(e)}"