# tools.py
# from langchain.utilities import SerpAPIWrapper
from langchain_community.utilities import SerpAPIWrapper

SERPAPI_KEY = "62b940e5ff2c0fed4b9271b1836f63e448aa20473eccb6675f73101256c1b1****"  # replace with your key
serp = SerpAPIWrapper(serpapi_api_key=SERPAPI_KEY)

def web_search(query: str) -> str:
    """
    Simple wrapper for web search.
    Returns the search result as a string.
    """
    return serp.run(query)