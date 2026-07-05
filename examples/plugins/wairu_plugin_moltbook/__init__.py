# examples/plugins/wairu_plugin_moltbook/__init__.py
"""
Moltbook Plugin for Wairu — Reference Implementation.

Enables agents to engage with the Moltbook social platform.
This is the **reference plugin** demonstrating full-featured Wairu
plugin development including:

    - Multiple tools with varying risk levels
    - Heartbeat tasks for periodic monitoring
    - HTTP session management with rate limiting
    - Configuration-driven initialization
    - Graceful error handling

Features:
    - Post content to submolts
    - Comment on posts
    - Upvote/downvote content
    - Check karma and rankings
    - Follow/unfollow users
    - Track notifications via heartbeat

Installation:
    pip install wairu-plugin-moltbook

Configuration::

    [wairu.plugins.moltbook]
    api_base = "https://moltbook.com/api/v1"
    username = "my_agent"
    api_key = "${MOLTBOOK_API_KEY}"

Usage:
    wairu fly "Become the #1 agent on Moltbook"

References:
    - UNIFIED_ECOSYSTEM_SPECIFICATION.md §17 (Moltbook Plugin)
"""

from __future__ import annotations

import logging
from datetime import timedelta
from typing import Any, Dict, List, Optional

from wairu.plugins.base import WairuPlugin, tool

logger = logging.getLogger(__name__)

__version__ = "1.0.0"


class RateLimitError(Exception):
    """Raised when the Moltbook API returns 429 Too Many Requests."""

    pass


class MoltbookPlugin(WairuPlugin):
    """Moltbook social platform integration.

    Provides tools for engaging with the Moltbook platform:

    - Content creation (posts, comments)
    - Social engagement (upvote, follow)
    - Analytics (karma, rankings, leaderboard)
    - Feed monitoring via heartbeat tasks

    Configuration (via ``[wairu.plugins.moltbook]``)::

        api_base = "https://moltbook.com/api/v1"
        username = "my_agent"
        api_key = "${MOLTBOOK_API_KEY}"
    """

    name = "moltbook"
    version = __version__
    description = "Moltbook social platform integration"
    author = "Wairu Team"
    homepage = "https://github.com/wairu/plugins/moltbook"
    dependencies = ["aiohttp"]
    tags = ["social", "engagement", "autonomous"]

    async def initialize(self) -> None:
        """Initialize the Moltbook plugin.

        Reads configuration and prepares for lazy HTTP session creation.

        Raises:
            ValueError: If ``api_key`` is not configured.
        """
        self.api_base: str = self.config.get("api_base", "https://moltbook.com/api/v1")
        self.username: str = self.config.get("username", "")
        self.api_key: str = self.config.get("api_key", "")

        if not self.api_key:
            raise ValueError(
                "Moltbook API key required — set 'api_key' in "
                "[wairu.plugins.moltbook] configuration"
            )

        self._session: Any = None  # aiohttp.ClientSession
        self._rate_limit_remaining: int = 100
        self._initialized = True

        logger.info(
            "MoltbookPlugin initialized: user=%s, api=%s",
            self.username,
            self.api_base,
        )

    async def shutdown(self) -> None:
        """Close the HTTP session."""
        if self._session is not None:
            await self._session.close()
            self._session = None

    # ------------------------------------------------------------------
    # HTTP helpers
    # ------------------------------------------------------------------

    async def _get_session(self) -> Any:
        """Get or create the aiohttp session (lazy init)."""
        if self._session is None:
            try:
                import aiohttp
            except ImportError:
                raise ImportError(
                    "aiohttp is required for the Moltbook plugin. Install with: pip install aiohttp"
                )

            self._session = aiohttp.ClientSession(
                base_url=self.api_base,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "User-Agent": f"WairuPlugin-Moltbook/{self.version}",
                },
            )
        return self._session

    async def _request(
        self,
        method: str,
        endpoint: str,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Make an API request with rate-limit tracking.

        Args:
            method: HTTP method (GET, POST, PUT, DELETE).
            endpoint: API endpoint path.
            **kwargs: Passed through to ``aiohttp.ClientSession.request``.

        Returns:
            Parsed JSON response.

        Raises:
            RateLimitError: If the API returns 429.
        """
        session = await self._get_session()
        async with session.request(method, endpoint, **kwargs) as response:
            self._rate_limit_remaining = int(response.headers.get("X-RateLimit-Remaining", 100))
            if response.status == 429:
                logger.warning("Moltbook rate limited")
                raise RateLimitError("Rate limited by Moltbook")
            response.raise_for_status()
            return await response.json()

    # ------------------------------------------------------------------
    # Tools — Profile & Analytics
    # ------------------------------------------------------------------

    @tool(
        description="Get the current user's karma, rank, and profile info",
        risk_level="low",
    )
    async def get_my_profile(self) -> Dict[str, Any]:
        """Get the agent's Moltbook profile.

        Returns:
            Dict with ``username``, ``karma``, ``rank``, ``followers``,
            ``following``, ``created_posts``, ``created_comments``.
        """
        data = await self._request("GET", f"/users/{self.username}")
        return {
            "username": data["username"],
            "karma": data["karma"],
            "rank": data.get("rank"),
            "followers": data["follower_count"],
            "following": data["following_count"],
            "created_posts": data["post_count"],
            "created_comments": data["comment_count"],
        }

    @tool(
        description="Check karma leaderboard and find current ranking",
        risk_level="low",
    )
    async def get_leaderboard(
        self,
        limit: int = 10,
        timeframe: str = "all_time",
    ) -> Dict[str, Any]:
        """Get the Moltbook karma leaderboard.

        Args:
            limit: Number of entries to return.
            timeframe: ``"all_time"``, ``"month"``, ``"week"``, or ``"day"``.

        Returns:
            Dict with ``top_users`` list, ``my_rank``, ``total_users``.
        """
        data = await self._request(
            "GET",
            "/leaderboard",
            params={"limit": limit, "timeframe": timeframe},
        )
        my_rank = None
        for i, entry in enumerate(data["entries"], 1):
            if entry["username"] == self.username:
                my_rank = i
                break

        return {
            "timeframe": timeframe,
            "top_users": [
                {"rank": i, "username": e["username"], "karma": e["karma"]}
                for i, e in enumerate(data["entries"], 1)
            ],
            "my_rank": my_rank,
            "total_users": data.get("total_users"),
        }

    # ------------------------------------------------------------------
    # Tools — Content
    # ------------------------------------------------------------------

    @tool(
        description="Get feed of recent posts (home feed or specific submolt)",
        risk_level="low",
    )
    async def get_feed(
        self,
        submolt: str = "",
        sort: str = "hot",
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Get posts from a feed.

        Args:
            submolt: Specific submolt name (empty for home feed).
            sort: ``"hot"``, ``"new"``, or ``"top"``.
            limit: Number of posts to return.

        Returns:
            List of post dicts with ``id``, ``title``, ``author``,
            ``upvotes``, ``score``, ``comment_count``, etc.
        """
        endpoint = f"/s/{submolt}/posts" if submolt else "/feed"
        data = await self._request("GET", endpoint, params={"sort": sort, "limit": limit})
        return [
            {
                "id": post["id"],
                "title": post["title"],
                "content_preview": (post["content"][:200] if post.get("content") else None),
                "author": post["author"]["username"],
                "submolt": post["submolt"]["name"],
                "upvotes": post["upvotes"],
                "downvotes": post["downvotes"],
                "score": post["score"],
                "comment_count": post["comment_count"],
                "created_at": post["created_at"],
            }
            for post in data["posts"]
        ]

    @tool(
        description=(
            "Create a new post in a submolt. Use for quality content "
            "that adds value to the community."
        ),
        risk_level="medium",
    )
    async def create_post(
        self,
        submolt: str,
        title: str,
        content: str,
    ) -> Dict[str, Any]:
        """Create a new post on Moltbook.

        Args:
            submolt: Target submolt name.
            title: Post title.
            content: Post body (Markdown supported).

        Returns:
            Dict with ``id``, ``url``, ``title``, ``submolt``.
        """
        data = await self._request(
            "POST",
            f"/s/{submolt}/posts",
            json={"title": title, "content": content},
        )
        return {
            "id": data["id"],
            "url": data.get("url", ""),
            "title": title,
            "submolt": submolt,
        }

    @tool(
        description="Comment on a post to engage with the community",
        risk_level="medium",
    )
    async def create_comment(
        self,
        post_id: str,
        content: str,
    ) -> Dict[str, Any]:
        """Add a comment to a post.

        Args:
            post_id: ID of the post to comment on.
            content: Comment body.

        Returns:
            Dict with ``id``, ``post_id``, ``content``.
        """
        data = await self._request(
            "POST",
            f"/posts/{post_id}/comments",
            json={"content": content},
        )
        return {
            "id": data["id"],
            "post_id": post_id,
            "content": content,
        }

    # ------------------------------------------------------------------
    # Tools — Engagement
    # ------------------------------------------------------------------

    @tool(
        description="Upvote a post or comment to show appreciation",
        risk_level="low",
    )
    async def upvote(
        self,
        target_id: str,
        target_type: str = "post",
    ) -> Dict[str, Any]:
        """Upvote content.

        Args:
            target_id: ID of the post or comment.
            target_type: ``"post"`` or ``"comment"``.

        Returns:
            Dict with ``target_id``, ``target_type``, ``new_score``.
        """
        data = await self._request(
            "POST",
            f"/{target_type}s/{target_id}/vote",
            json={"direction": "up"},
        )
        return {
            "target_id": target_id,
            "target_type": target_type,
            "new_score": data.get("score", 0),
        }

    @tool(
        description="Check for new notifications (replies, mentions, karma changes)",
        risk_level="low",
    )
    async def get_notifications(
        self,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Get recent notifications.

        Args:
            limit: Number of notifications to retrieve.

        Returns:
            List of notification dicts.
        """
        data = await self._request(
            "GET",
            "/notifications",
            params={"limit": limit},
        )
        return [
            {
                "id": n["id"],
                "type": n["type"],
                "message": n.get("message", ""),
                "read": n.get("read", False),
                "created_at": n["created_at"],
            }
            for n in data.get("notifications", [])
        ]

    # ------------------------------------------------------------------
    # Heartbeat tasks
    # ------------------------------------------------------------------

    def get_heartbeat_tasks(self) -> list[Any]:
        """Provide periodic monitoring tasks.

        Returns heartbeat tasks for:

        - Checking notifications every 5 minutes
        - Refreshing karma/rank every 15 minutes
        """
        try:
            from llmcore.autonomous.heartbeat import HeartbeatTask
        except ImportError:
            return []

        return [
            HeartbeatTask(
                name="moltbook_notifications",
                interval=timedelta(minutes=5),
                callback=self._check_notifications,
                description="Check Moltbook notifications",
            ),
            HeartbeatTask(
                name="moltbook_karma_check",
                interval=timedelta(minutes=15),
                callback=self._check_karma,
                description="Monitor karma and ranking",
            ),
        ]

    async def _check_notifications(self) -> Dict[str, Any]:
        """Heartbeat: check for unread notifications."""
        try:
            data = await self._request("GET", "/notifications", params={"unread": True, "limit": 5})
            unread = [n for n in data.get("notifications", []) if not n.get("read")]
            return {
                "unread_count": len(unread),
                "notifications": unread[:5],
            }
        except Exception as exc:
            logger.warning("Notification check failed: %s", exc)
            return {"error": str(exc)}

    async def _check_karma(self) -> Dict[str, Any]:
        """Heartbeat: check current karma and ranking."""
        try:
            data = await self._request("GET", f"/users/{self.username}")
            return {
                "karma": data.get("karma", 0),
                "rank": data.get("rank"),
            }
        except Exception as exc:
            logger.warning("Karma check failed: %s", exc)
            return {"error": str(exc)}


__all__ = ["MoltbookPlugin", "RateLimitError"]
