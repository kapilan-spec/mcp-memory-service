- **Optional HydraDB graph backend (`MCP_GRAPH_BACKEND=hydradb`).**
  Association and entity traversal can run on a HydraDB Bolt database while
  memories stay on sqlite-vec, hybrid, cloudflare, or milvus. Install the
  driver with the `hydradb` extra (`neo4j`). Unset, or `default`, keeps the
  existing SQLite or Milvus graph.
