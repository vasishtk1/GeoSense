"""Store and fetch the processed dataset in a private Hugging Face repo.

The access token is never written in code. In Colab, read it from the
Secrets panel:

    from google.colab import userdata
    token = userdata.get("HF_TOKEN")
"""

from huggingface_hub import HfApi, snapshot_download

DATA_REPO = "vasishtk1/geosense-data"


def upload(folder, token, repo_id=DATA_REPO):
    """Create the private dataset repo if needed and upload `folder` to it.

    upload_large_folder resumes where it left off if the session drops.
    """
    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    api.upload_large_folder(repo_id=repo_id, folder_path=str(folder), repo_type="dataset")
    return f"https://huggingface.co/datasets/{repo_id}"


def pull(local_dir, token, repo_id=DATA_REPO, allow_patterns=None):
    """Download the processed dataset into `local_dir` (for training sessions).

    allow_patterns limits the download to matching files, for example
    ["geocells.csv", "metadata/*"] when the photos are not needed.
    """
    snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=str(local_dir), token=token,
                      allow_patterns=allow_patterns)
    return local_dir
