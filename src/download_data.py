from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="HuggingFaceFW/fineweb",
    repo_type="dataset",
    local_dir="./fineweb",
    allow_patterns="sample/10BT/*",
    dry_run=False,
)
