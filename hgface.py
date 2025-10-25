from huggingface_hub import hf_hub_download

# Model repo and file
repo_id = "microsoft/Phi-3-mini-4k-instruct-gguf"
filename = "Phi-3-mini-4k-instruct-q4.gguf"

# Download to your models folder
path = hf_hub_download(
    repo_id=repo_id,
    filename=filename,
    local_dir="./models",
    local_dir_use_symlinks=False
)

print("Downloaded to:", path)
