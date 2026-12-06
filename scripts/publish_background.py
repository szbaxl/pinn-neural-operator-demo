"""Create a public GitHub repository and push using local Git credentials.

No browser interaction; credentials remain in memory and are never printed.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import urllib.error
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", default="szbaxl")
    parser.add_argument("--repository", default="pinn-neural-operator-demo")
    args = parser.parse_args()
    if not all(re.fullmatch(r"[A-Za-z0-9_.-]+", v) for v in (args.owner, args.repository)):
        raise ValueError("Invalid account or repository name")
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env.update(GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="never")
    # urllib detects the Windows system proxy; Git only reads explicit settings.
    # Forward it to this subprocess without changing global Git/network settings.
    proxies = urllib.request.getproxies()
    if proxies.get("https"):
        env.setdefault("HTTPS_PROXY", proxies["https"])
    def git(*commands, **kwargs):
        return subprocess.run(["git", *commands], cwd=root, env=env, text=True, **kwargs)
    if git("status", "--porcelain", capture_output=True, check=True).stdout.strip():
        raise RuntimeError("Commit all source changes before uploading")
    credential = git("credential", "fill", input=f"protocol=https\nhost=github.com\nusername={args.owner}\n\n",
                     capture_output=True, timeout=30)
    values = dict(line.split("=", 1) for line in credential.stdout.splitlines() if "=" in line)
    token = values.get("password")
    if not token:
        raise RuntimeError("No local GitHub credential available; authenticate Git first")
    def request(path, payload=None):
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request("https://api.github.com"+path, data=data,
                                     headers={"Authorization": "Bearer "+token,
                                              "Accept": "application/vnd.github+json",
                                              "Content-Type": "application/json",
                                              "User-Agent": "opentwin-publisher"})
        with urllib.request.urlopen(req, timeout=30) as response:
            return json.load(response)
    user = request("/user")["login"]
    if user.casefold() != args.owner.casefold():
        raise RuntimeError(f"Unexpected authenticated account: {user}")
    repo_path = f"/repos/{args.owner}/{args.repository}"
    try:
        repository = request(repo_path)
    except urllib.error.HTTPError as error:
        if error.code != 404:
            raise
        repository = request("/user/repos", {"name": args.repository, "private": False,
            "description": "Hands-on demos of PINNs, DeepONet and inverse problems, with conditional flows and sensor-design experiments",
            "auto_init": False})
    remote = repository["clone_url"]
    expected = f"https://github.com/{args.owner}/{args.repository}.git"
    if remote.casefold() != expected.casefold():
        raise RuntimeError("Unexpected repository destination")
    origin = git("remote", "get-url", "origin", capture_output=True)
    if origin.returncode == 0 and origin.stdout.strip().casefold() != expected.casefold():
        raise RuntimeError("Existing origin differs; refusing to change upload destination")
    if origin.returncode != 0:
        git("remote", "add", "origin", remote, check=True)
    git("push", "-u", "origin", "main", check=True, timeout=180)
    local_sha = git("rev-parse", "HEAD", capture_output=True, check=True).stdout.strip()
    remote_sha = request(repo_path+"/commits/main")["sha"]
    if local_sha != remote_sha:
        raise RuntimeError("Remote commit did not match the local commit")
    print(json.dumps({"repository": repository["html_url"], "private": repository["private"],
                      "verified_commit": remote_sha}, indent=2))


if __name__ == "__main__":
    main()
