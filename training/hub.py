"""Keep checkpoints, results and exported models in a private Hugging Face repo.

Colab sessions can disconnect at any time, so every epoch is uploaded and a
new session can pick up where the last one stopped. The token comes from the
HF_TOKEN environment variable, which the notebook fills from Colab Secrets.
"""

from huggingface_hub import HfApi, snapshot_download

MODEL_REPO = "vasishtk1/geosense-models"
# Public: holds only the files the website downloads (model.json, shards, cells.json).
PUBLIC_REPO = "vasishtk1/geosense-mobilenetv3"


def push_folder(folder, path_in_repo, message, repo_id=MODEL_REPO):
    """Upload a folder and return the new commit id. A missing repo is created private."""
    api = HfApi()
    api.create_repo(repo_id, private=True, exist_ok=True)
    info = api.upload_folder(repo_id=repo_id, folder_path=str(folder), path_in_repo=path_in_repo,
                             commit_message=message)
    return info.oid


def fetch_folder(path_in_repo, local_dir, repo_id=MODEL_REPO):
    """Download one folder of the repo. Files land in local_dir/path_in_repo."""
    snapshot_download(repo_id=repo_id, allow_patterns=[f"{path_in_repo}/*"], local_dir=str(local_dir))
