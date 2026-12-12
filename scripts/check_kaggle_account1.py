#!/usr/bin/env python3
"""Read-only offline guard for ONE Kaggle account from local ignored key.txt.

Does NOT print, copy, upload or authorize tokens, or start a Kaggle GPU.
No credentials are committed to GitHub.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

DEFAULT_KEY = Path.home()/"Documents/NCKH/uav_network/key.txt"


def validate_account1_file(path: Path) -> dict:
    obj=json.loads(path.read_text(encoding="utf-8"))
    kaggle=obj.get("kaggle")
    if not isinstance(kaggle,dict) or not isinstance(kaggle.get("accounts"),list):
        raise ValueError("kaggle.accounts must be a list")
    accounts=kaggle["accounts"]
    if len(accounts)!=1:
        raise ValueError("Exactly one Kaggle account is allowed: account_1")
    account=accounts[0]
    if not isinstance(account,dict) or set(account)!={"name","token","enabled"}:
        raise ValueError("Only name/token/enabled supported")
    if account.get("name")!="account_1" or account.get("enabled") is not True:
        raise ValueError("Only enabled account_1 is permitted")
    token=account.get("token")
    if not isinstance(token,str) or not token.strip() or len(token.strip())<20:
        raise ValueError("account_1 token missing or short")
    return {"active_accounts":["account_1"],"other_sections_preserved":sorted(set(obj)-{"kaggle"})}


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key-file",type=Path,default=DEFAULT_KEY)
    args=parser.parse_args()
    result=validate_account1_file(args.key_file)
    print(json.dumps(result))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
