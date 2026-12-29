"""What an organisation allows (external inference plan, §5.16, C22b; CD15, CD76). For the Team edition.

One place decides, and everything asks here at the moment it matters: a changed settings file or a restored backup can't
get around it. The user's own choices stay in the settings and count again when the policy ends. This guards against
mistakes, not against somebody with an administrator's rights.
"""
from __future__ import annotations

from typing import Any

from core import policy
from core.policy.addresses import fits, plain_host

NONE_ALLOWED = "None of the connections here is allowed. Ask whoever looks after your computer."
NOT_ENFORCED = "Your organisation's restrictions need a Qube Team license. They are not enforced on this device."
_PROFILE, _ADDRESSES = "policy.org_profile_enforce", "policy.external_server_allowlist"


def _needed(now: policy.Policy) -> set[str]:
    """The features that a policy's restrictions need. It asks no licence, so that nothing changes without a policy."""
    found = {_PROFILE} if now.engine != "any" or not now.allow_user_connections or now.require_tls or now.egress_record else set()
    return found | ({_ADDRESSES} if now.allowed_base_urls is not None else set())


def _has(feature: str) -> bool:
    from core.capabilities import has_feature  # it reads the licence, which can be the policy's

    return has_feature(feature)


def covered(now: policy.Policy, document: Any) -> bool:
    """Whether this licence, or None, is enough for the restrictions of this policy."""
    from core.capabilities import FEATURE_CAPABILITY_REGISTRY, capabilities_for_tier

    ids = {FEATURE_CAPABILITY_REGISTRY[feature] for feature in _needed(now)}
    granted = {i for i, on in capabilities_for_tier(document.tier).items() if on} | set(document.entitlements) if document else set()
    return ids <= granted


def wanted() -> bool:
    return bool(_needed(policy.current()))


def lacks_license() -> bool:
    """Whether the policy has restrictions that don't count here, for want of a Team licence."""
    return not all(map(_has, _needed(policy.current())))


def engine() -> str:
    """The only engine allowed, ``external`` or ``internal``. Empty: the user chooses."""
    only = policy.current().engine
    return only if only != "any" and _has(_PROFILE) else ""


def engine_for(chosen: str) -> str:
    """The engine that is used when the user has chosen this one."""
    return engine() or chosen


def own_connections() -> bool:
    """Whether the user may use servers that they have added. LM Studio and Ollama on this computer come with Qube and aren't
    meant: the addresses decide about them."""
    return policy.current().allow_user_connections or not _has(_PROFILE)


def allows_address(url: str) -> bool:
    """Whether a connection may have this address. The organisation's own connections need one that is allowed, too."""
    rules = policy.current().allowed_base_urls
    return rules is None or not _has(_ADDRESSES) or any(fits(rule, url) for rule in rules)


def requires_tls() -> bool:
    """Whether every server but those on this computer needs https://."""
    return policy.current().require_tls and _has(_PROFILE)


def records_egress() -> bool:
    """Whether each request to a server gets a line in a file here (C23a)."""
    return policy.current().egress_record and _has(_PROFILE)


def allows_http(host: str) -> bool:
    """Whether the organisation vouches for a server without encryption that Qube would take for one on the internet (CD75). It
    permits something, so it needs no licence, but an administrator's word."""
    now = policy.current()
    return now.trusted and plain_host(host) in map(plain_host, now.allow_http_hosts)


def why_not(*, own: bool, url: str) -> str:
    """Why no request may go to a server, ``own`` or not, at this address; empty when it may. The client asks before each one, so
    what isn't allowed gets nothing, whatever its caller believes."""
    who = policy.organisation(first=True)
    if engine() == "internal":
        return f"{who} allows only the built-in engine."
    if own and not own_connections():
        reason = f"{who} has switched off connections of your own."
    elif not allows_address(url):
        reason = f"{who} doesn't allow this server's address."
    else:
        return ""
    return f"{reason} {'Choose another one in Settings → AI & Models.' if _any_connection() else NONE_ALLOWED}"


def none_allowed() -> bool:
    return not _any_connection()


def _any_connection() -> bool:
    from core.inference.connections import ConnectionStore

    return bool(ConnectionStore().all())


def shut_out(now: policy.Policy) -> list[str]:
    """The ids of a policy's connections that its own restrictions don't allow: a mistake, which the policy's check names."""
    from core.inference.locality import host_of, says_this_computer

    def allowed(url: str) -> bool:
        listed = now.allowed_base_urls is None or any(fits(rule, url) for rule in now.allowed_base_urls)
        return listed and not (now.require_tls and url.startswith("http://") and not says_this_computer(host_of(url)))

    return [m.connection.id.removeprefix(policy.MANAGED) for m in now.connections if not allowed(m.connection.base_url)]


def described() -> list[str]:
    """What counts here, in sentences for the user."""
    texts = []
    if engine() == "external":
        texts.append("Chats go to a server. The built-in engine is switched off.")
    elif engine() == "internal":
        texts.append("Chats stay on this computer, with the built-in engine. Servers are switched off.")
    if not own_connections() and engine() != "internal":
        texts.append("Connections of your own are switched off. Those that you had stay saved.")
    if engine() != "internal":
        if policy.current().allowed_base_urls is not None and _has(_ADDRESSES):
            texts.append("Only servers with certain addresses can be used." + ("" if _any_connection() else f" {NONE_ALLOWED}"))
        if requires_tls():
            texts.append("Servers that aren't on this computer need an address that starts with https://.")
        if records_egress():
            texts.append("Qube keeps a record of its requests to servers: when, to which server, what for, and how much was sent. Your messages "
                         "aren't in it. It is in the file logs/inference_egress.jsonl in Qube's folder, and Qube doesn't send it anywhere.")
    if lacks_license():
        texts.append(NOT_ENFORCED)
    return texts
