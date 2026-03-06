import sys
from pathlib import Path

import uvicorn
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def main() -> None:
    from supportiq.settings import get_settings

    load_dotenv()
    settings = get_settings()
    uvicorn.run(
        "supportiq.api:app",
        host=settings.host,
        port=settings.port,
        reload=False,
        timeout_keep_alive=10,
    )


if __name__ == "__main__":
    main()
