import httpx
import streamlit as st

st.title("Local Research Summarizer")
tenant = st.sidebar.text_input("Tenant scope", "personal")
st.sidebar.caption("Explicit scope only; anyone who knows a scope can use it. This is not production authentication.")
headers = {"X-Tenant-ID": tenant}
base = "http://127.0.0.1:8000"


def query(operation, variables=None):
    response = httpx.post(base + "/graphql", headers=headers, json={"query": operation, "variables": variables or {}}, timeout=1800)
    response.raise_for_status()
    result = response.json()
    if result.get("errors"):
        raise ValueError(result["errors"])
    return result["data"]


try:
    files = st.file_uploader("PDF or TXT documents", type=["pdf", "txt"], accept_multiple_files=True)
    if st.button("Index documents") and files:
        with st.spinner("Extracting and indexing…"):
            response = httpx.post(base + "/upload", headers=headers, files=[("files", (file.name, file.getvalue())) for file in files], timeout=1800)
            response.raise_for_status()
            st.write(response.json())
    documents = query("{ documents }")["documents"]
    if documents:
        document = st.selectbox("Document", list(documents), format_func=lambda key: documents[key])
        if st.button("Summarize whole document"):
            with st.spinner("Summarizing every section…"):
                st.write(query("query($id:String!){summarize(document:$id)}", {"id": document})["summarize"])
    question = st.text_input("Question")
    action = st.radio("Action", ["Grounded answer", "Vector search"])
    if st.button("Ask") and question:
        field = "answer" if action == "Grounded answer" else "search"
        with st.spinner("Reading evidence…"):
            result = query(f"query($q:String!){{{field}(question:$q)}}", {"q": question})[field]
            if field == "answer":
                st.markdown(result["text"])
                for index, source in enumerate(result["sources"], 1):
                    with st.expander(f"S{index}: {source['source']}, page {source['page']}"):
                        st.write(source["text"])
            else:
                st.write(result)
except (httpx.HTTPError, ValueError) as error:
    st.error(f"Request failed: {error}. Check backend and Ollama terminals.")
