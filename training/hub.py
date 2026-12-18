"""Keep checkpoints, results and exported models in a private Hugging Face repo.

Colab sessions can disconnect at any time, so every epoch is uploaded and a
new session can pick up where the last one stopped. The token comes from the
HF_TOKEN environment variable, which the notebook fills from Colab Secrets.
"""

from huggingface_hub import HfApi, snapshot_download

MODEL_REPO = "vasishtk1/geosense-models"


def push_folder(folder, path_in_repo, message, repo_id=MODEL_REPO):
    api = HfApi()
    api.create_repo(repo_id, private=True, exist_ok=True)
    api.upload_folder(repo_id=repo_id, folder_path=str(folder), path_in_repo=path_in_repo, commit_message=message)


def fetch_folder(path_in_repo, local_dir, repo_id=MODEL_REPO):
    """Download one folder of the repo. Files land in local_dir/path_in_repo."""
    snapshot_download(repo_id=repo_id, allow_patterns=[f"{path_in_repo}/*"], local_dir=str(local_dir))
