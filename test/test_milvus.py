from utils.clients.milvus_utils import get_milvus_client

if __name__ == "__main__":
    cli = get_milvus_client()
    colls = cli.list_collections()
    print("Milvus 连通成功，现有集合：", colls)