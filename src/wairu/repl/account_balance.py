"""Read provider-reported balances from explicitly selected llmcore instances."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Mapping
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from urllib.parse import urlsplit

from wairu.credentials import (
    CredentialError,
    _load_provider_config,
    _origin,
    _provider_entries,
    open_provider_instance,
    provider_instance_name,
)

_BALANCE_METHODS = {
    "deepseek": "get_balance",
    "gpuai": "get_balance",
    "kimi": "check_balance",
    "moonshot": "check_balance",
    "openrouter": "get_key_usage",
    "poe": "get_balance_details",
}
_TIMEOUT = 12


async def read_provider_account(session, requested: str | None) -> dict:
    """Resolve one exact instance and return only the documented balance fields."""
    if requested is None:
        if getattr(getattr(session, "_router", None), "enabled", False):
            raise ValueError("Choose an exact instance with /usage account INSTANCE when routing is automatic.")
        requested = session.get_session_info().get("provider")
        if requested in (None, "pool"):
            raise ValueError("Choose an exact instance with /usage account INSTANCE.")
    if (name := provider_instance_name(requested)) is None:
        raise ValueError("Use /usage account [INSTANCE].")

    client = getattr(session, "_llmcore", None)
    try:
        config = client.config if client is not None else await asyncio.to_thread(_load_provider_config, session)
        settings = _provider_entries(config).get(name)
    except Exception:
        raise ValueError("Could not read the effective provider configuration.") from None
    if settings is None:
        raise ValueError("Unknown configured provider instance. See /status providers.")
    kind = settings["type"]
    if (method := _BALANCE_METHODS.get(kind)) is None:
        raise ValueError("This adapter has no provider balance lookup in Wairu.")
    try:
        origin = _origin(settings["base_url"]) if settings.get("base_url") else None
    except CredentialError as exc:
        raise ValueError(str(exc)) from None
    if kind == "poe" and origin not in {None, "https://api.poe.com", "https://api.poe.com:443"}:
        raise ValueError("Poe balance lookup requires an instance configured for api.poe.com.")
    if kind in {"kimi", "moonshot"} and origin and urlsplit(origin).hostname == "api.kimi.com":
        raise ValueError("Kimi Code plan quotas require account sign-in. This lookup supports Moonshot API balances.")

    keys = getattr(session, "_session_provider_keys", None)
    try:
        async with asyncio.timeout(_TIMEOUT):
            if client is not None and name in client.get_available_providers():
                payload = await _fetch(client.get_provider(name), method)
            else:
                async with open_provider_instance(name, settings, session_keys=keys) as provider:
                    payload = await _fetch(provider, method)
    except TimeoutError:
        raise ValueError("Provider balance lookup timed out.") from None
    except Exception as exc:
        raise ValueError(_lookup_error(exc)) from None

    if payload is None:
        raise ValueError("This llmcore build has no account lookup for the selected adapter.")
    rows = _balance_fields(kind, origin, payload)
    if not rows:
        raise ValueError("The provider returned no usable balance data.")
    return {
        "schema": "wairu.provider_account.v1",
        "instance": name,
        "provider_type": kind,
        "scope": "api_key" if kind == "openrouter" else "account",
        "observed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metrics": [{"label": label, "value": value} for label, value in rows],
    }


def provider_account_rows(report: dict) -> list[tuple[str, str]]:
    heading = "Provider API key" if report["scope"] == "api_key" else "Provider account"
    return [(heading, report["instance"]), *((row["label"], row["value"]) for row in report["metrics"]),
            ("Observed at", report["observed_at"])]


async def account_balance_rows(session, requested: str | None) -> list[tuple[str, str]]:
    return provider_account_rows(await read_provider_account(session, requested))


async def _fetch(provider, method: str):
    operation = getattr(provider, method, None)
    return await operation() if callable(operation) else None


def _lookup_error(exc: Exception) -> str:
    current: BaseException | None = exc
    for _ in range(3):
        if current is None:
            break
        status = getattr(current, "status_code", None) or getattr(getattr(current, "response", None), "status_code", None)
        if status in (401, 403):
            return "The provider rejected the balance lookup. Check /auth and account permissions."
        if status == 404:
            return "The configured endpoint has no balance lookup."
        if status == 429:
            return "The provider rate-limited the balance lookup. Try again later."
        current = current.__cause__ or current.__context__
    return "Could not read the provider balance. Check /auth and the configured endpoint."


def _amount(value) -> str | None:
    if type(value) not in (int, float, str):
        return None
    if isinstance(value, str) and not re.fullmatch(r"-?[0-9]{1,24}(?:\.[0-9]{1,24})?", value):
        return None
    try:
        amount = Decimal(str(value))
    except (ValueError, InvalidOperation):
        return None
    if not amount.is_finite() or amount.copy_abs() >= Decimal("1e24") or amount.as_tuple().exponent < -24:
        return None
    return f"{amount:,f}"


def _balance_fields(kind: str, origin: str | None, payload) -> list[tuple[str, str]]:
    if kind == "gpuai":
        from llmcore.runtimes import AccountBalance

        if not isinstance(payload, AccountBalance) or not payload.ok:
            return []
        credit = _amount(payload.balance_usd)
        burn = _amount(payload.burn_usd_per_hour)
        rows = []
        if credit is not None:
            rows.append(("Wallet balance · USD", f"{payload.balance_usd:,.2f}"))
        if type(payload.auto_pay) is bool:
            rows.append(("Auto-pay", "On" if payload.auto_pay else "Off"))
        if rows or burn is not None:
            rows.append(("GPU rental burn rate · USD/h",
                         f"{payload.burn_usd_per_hour:,.2f}" if burn is not None else "Unknown"))
        return rows
    if not isinstance(payload, Mapping):
        return []
    if kind == "deepseek":
        return _deepseek_fields(payload)
    if kind == "openrouter":
        return _openrouter_fields(payload)
    if kind == "poe":
        points = payload.get("current_point_balance")
        return [("Available points", f"{points:,}")] if type(points) is int and abs(points) < 10**24 else []

    # Moonshot's global API documents USD. An override may report its own currency.
    currency = payload.get("currency")
    if not isinstance(currency, str) or not re.fullmatch(r"[A-Z]{3}", currency):
        currency = "USD" if origin in {None, "https://api.moonshot.ai", "https://api.moonshot.ai:443"} else "currency unspecified"
    return [
        (f"{label} · {currency}", amount)
        for key, label in (
            ("available_balance", "Available balance"),
            ("cash_balance", "Cash"),
            ("voucher_balance", "Vouchers"),
        )
        if (amount := _amount(payload.get(key))) is not None
    ]


def _deepseek_fields(payload: Mapping) -> list[tuple[str, str]]:
    rows = []
    if type(available := payload.get("is_available")) is bool:
        rows.append(("Balance sufficient for API calls", "Yes" if available else "No"))
    balances = payload.get("balance_infos")
    if not isinstance(balances, list):
        return rows
    seen = set()
    for item in balances[:8]:
        if not isinstance(item, Mapping):
            continue
        currency = item.get("currency")
        if currency not in ("USD", "CNY") or currency in seen:
            continue
        if (total := _amount(item.get("total_balance"))) is None:
            continue
        seen.add(currency)
        rows.append((f"Available balance · {currency}", total))
        for key, label in (("granted_balance", "Granted"), ("topped_up_balance", "Topped up")):
            if (amount := _amount(item.get(key))) is not None:
                rows.append((f"{label} · {currency}", amount))
    return rows


def _openrouter_fields(payload: Mapping) -> list[tuple[str, str]]:
    rows = [(f"{label} · USD", amount) for key, label in (
        ("limit", "Key spending limit"), ("limit_remaining", "Key limit remaining"),
        ("usage", "Reported key spend"), ("usage_daily", "Daily key spend"),
        ("usage_weekly", "Weekly key spend"), ("usage_monthly", "Monthly key spend"),
        ("byok_usage", "Reported BYOK spend"), ("byok_usage_daily", "Daily BYOK spend"),
        ("byok_usage_weekly", "Weekly BYOK spend"), ("byok_usage_monthly", "Monthly BYOK spend"),
    ) if (amount := _amount(payload.get(key))) is not None]
    if "limit" in payload and payload["limit"] is None:
        rows.insert(0, ("Key spending limit", "No key cap"))
    if (reset := payload.get("limit_reset")) in ("daily", "weekly", "monthly", "lifetime"):
        rows.append(("Key limit reset", reset))
    if type(include := payload.get("include_byok_in_limit")) is bool:
        rows.append(("Key limit includes BYOK", "Yes" if include else "No"))
    if isinstance(budget := payload.get("effective_budget"), Mapping):
        rows.extend((f"Effective budget {label} · USD", amount) for key, label in (
            ("remaining_usd", "remaining"), ("limit_usd", "limit"), ("spend_usd", "spend"),
        ) if (amount := _amount(budget.get(key))) is not None)
        if (scope := budget.get("scope")) in ("key", "member", "workspace", "organization"):
            rows.append(("Effective budget scope", scope))
        if (interval := budget.get("reset_interval")) in ("daily", "weekly", "monthly", "lifetime"):
            rows.append(("Effective budget interval", interval))
        if isinstance(reset_at := budget.get("resets_at"), str) and re.fullmatch(r"[0-9T:+.Z-]{20,40}", reset_at):
            rows.append(("Effective budget resets at", reset_at))
        if type(include := budget.get("include_byok")) is bool:
            rows.append(("Effective budget includes BYOK", "Yes" if include else "No"))
    if isinstance(free := payload.get("free_model_daily_requests"), Mapping):
        for key in ("remaining", "limit", "used"):
            if type(count := free.get(key)) is int and 0 <= count < 2**63:
                rows.append((f"Free-model daily requests {key}", f"{count:,}"))
    return rows
