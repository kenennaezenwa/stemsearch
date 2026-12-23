"""Start the server: python -m stemsearch

It always listens on 127.0.0.1 only: the API can read files on this computer,
so it must not be reachable from the network.
"""

import argparse

import uvicorn

HOST = "127.0.0.1"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="stemsearch", description="Run StemSearch on this computer.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true", help="restart when the code changes (development)")
    args = parser.parse_args(argv)
    uvicorn.run("stemsearch.api:app", host=HOST, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
