"""Compatibility entry point for the isolated end-to-end suite."""
import asyncio
from pathlib import Path

from tests.verify import run


async def run_smoke_test():
    await run(Path("logs/offline.json"))


if __name__ == "__main__":
    asyncio.run(run_smoke_test())
