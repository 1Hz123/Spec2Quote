import os
import sys

from huggingface_hub import snapshot_download

REPO_LIST = [
    ("BAAI/bge-small-zh-v1.5", None),
]

def main():
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    base_model_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
    os.makedirs(base_model_dir, exist_ok=True)

    for repo_id, allow_files in REPO_LIST:
        print(f"\n=== Syncing {repo_id} ===")
        local_dir = os.path.join(base_model_dir, repo_id.replace("/", "_"))
        snapshot_download(
            repo_id=repo_id,
            local_dir=local_dir,
            force_download=False,
            allow_patterns=allow_files
        )
    print("\n✅ All models synced done!")

if __name__ == "__main__":
    sys.exit(main() or 0)
