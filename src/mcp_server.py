"""MCP (Model Context Protocol) 服务端：封装 arXiv 与 PubMed 实时文献检索工具。"""

import json
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("medical-literature-tools")


@mcp.tool()
def search_arxiv(query: str, max_results: int = 3) -> str:
    """检索 arXiv 最新论文摘要（适合 AI、医学影像深度学习方法检索）。"""
    encoded = urllib.parse.quote(query)
    url = (
        f"http://export.arxiv.org/api/query?search_query=all:{encoded}"
        f"&start=0&max_results={max_results}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "MedResearchAgent/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            xml_text = resp.read().decode("utf-8")
    except urllib.error.URLError as exc:
        return json.dumps({"error": f"arXiv 网络请求失败: {exc.reason}"}, ensure_ascii=False)

    root = ET.fromstring(xml_text)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    papers = []
    for entry in root.findall("atom:entry", ns):
        title = (entry.findtext("atom:title", default="", namespaces=ns) or "").strip()
        summary = (entry.findtext("atom:summary", default="", namespaces=ns) or "").strip()
        published = (entry.findtext("atom:published", default="", namespaces=ns) or "")[:10]
        link = entry.findtext("atom:id", default="", namespaces=ns) or ""
        papers.append(
            {
                "title": " ".join(title.split()),
                "published": published,
                "url": link,
                "abstract": " ".join(summary.split())[:600],
            }
        )
    return json.dumps(papers, ensure_ascii=False)


@mcp.tool()
def search_pubmed(query: str, max_results: int = 3) -> str:
    """检索 PubMed 生物医学文献（返回 PMID、标题与期刊年份）。"""
    encoded = urllib.parse.quote(query)
    esearch_url = (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
        f"?db=pubmed&term={encoded}&retmax={max_results}&retmode=json"
    )
    try:
        with urllib.request.urlopen(esearch_url, timeout=8) as resp:
            search_data = json.loads(resp.read().decode("utf-8"))
        id_list = search_data.get("esearchresult", {}).get("idlist", [])
        if not id_list:
            return json.dumps([], ensure_ascii=False)

        ids_param = ",".join(id_list)
        esummary_url = (
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
            f"?db=pubmed&id={ids_param}&retmode=json"
        )
        with urllib.request.urlopen(esummary_url, timeout=8) as resp:
            summary_data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        return json.dumps({"error": f"PubMed 网络请求失败: {exc.reason}"}, ensure_ascii=False)

    result_map = summary_data.get("result", {})
    papers = []
    for pmid in id_list:
        item = result_map.get(pmid, {})
        papers.append(
            {
                "pmid": pmid,
                "title": item.get("title", ""),
                "source": item.get("source", ""),
                "pubdate": item.get("pubdate", ""),
                "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            }
        )
    return json.dumps(papers, ensure_ascii=False)


if __name__ == "__main__":
    mcp.run(transport="stdio")
