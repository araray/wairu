"""Synchronization for asynchronous tests that observe public state changes."""

import asyncio


async def wait_for(check, *, timeout=4):
    async with asyncio.timeout(timeout):
        while not check():
            await asyncio.sleep(0.01)
