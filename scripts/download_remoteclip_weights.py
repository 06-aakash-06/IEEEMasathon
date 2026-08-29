"""
scripts/download_remoteclip_weights.py - Fetches the RemoteCLIP ViT-B-32 domain checkpoint
from HuggingFace (chendelong/RemoteCLIP) into experiments/results/remoteclip/.

This is a ~600MB download. On a slow connection this can take a long time; the download is
resumable (re-running this script continues a partial file). RemoteCLIP is treated as an
optional ensemble member -- DamageAssessmentPipeline runs fine without it, just with 4 of 5
members active.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEST = PROJECT_ROOT / "experiments" / "results" / "remoteclip" / "RemoteCLIP-ViT-B-32.pt"
URL = "https://huggingface.co/chendelong/RemoteCLIP/resolve/main/RemoteCLIP-ViT-B-32.pt"


def main():
    DEST.parent.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download
        print(f"Downloading RemoteCLIP-ViT-B-32.pt via huggingface_hub to {DEST.parent} ...")
        path = hf_hub_download(
            repo_id="chendelong/RemoteCLIP",
            filename="RemoteCLIP-ViT-B-32.pt",
            local_dir=str(DEST.parent),
        )
        # hf_hub_download may place it under a nested cache path; normalize to DEST.
        downloaded = Path(path)
        if downloaded != DEST:
            downloaded.replace(DEST)
        print(f"✅ Saved to {DEST}")
    except Exception as e:
        print(f"huggingface_hub download failed ({e}); falling back to direct curl-style download.")
        import urllib.request
        urllib.request.urlretrieve(URL, str(DEST))
        print(f"✅ Saved to {DEST}")

    print("Next step: python3 scripts/fit_remoteclip_head.py")


if __name__ == "__main__":
    sys.exit(main())
