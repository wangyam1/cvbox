r"""cvbox 智能快递纸箱质检平台统一启动入口（Mac / Windows 通用：python app.py）。

默认零配置启动 SQLite 本地数据库（无需安装 MySQL），自动初始化管理员与演示模式，
兼容 Apple Silicon / macOS 与 Intel i5 级 CPU（ONNX Runtime CPU）。
如需连接 MySQL，设置环境变量 DATABASE_URL=mysql://user:pass@host:port/db 即可。
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> int:
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))

    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")

    parser = argparse.ArgumentParser(description="Start cvbox parcel inspection web platform.")
    parser.add_argument("--host", default=os.environ.get("CVBOX_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("CVBOX_PORT", "5004")))
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()

    from backend.access import ensure_default_admin
    from backend.parcel_store import initialize, storage_backend

    print(f"[1/3] 初始化本地存储 ({storage_backend()}) ...")
    initialize()

    print("[2/3] 检查管理员账号 ...")
    username, password = ensure_default_admin()
    cred_file = ROOT / "instance" / "admin-login.txt"
    if password:
        print("=" * 56)
        print(f"首次启动已生成管理员账号：{username}")
        print(f"管理员密码：{password}")
        print(f"凭据保存至：{cred_file}")
        print("=" * 56)
    elif cred_file.is_file():
        print(f"    管理员账号就绪（凭据位于 {cred_file}；本机演示模式支持一键进入）")

    print(f"[3/3] 启动 cvbox 智能质检台: http://{args.host}:{args.port}")
    import uvicorn

    uvicorn.run("backend.app:app", host=args.host, port=args.port, reload=args.reload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
