"""Nothing of the user's leaves this computer before they agreed (external inference plan, §5.13, C13b; CD13).

They agree once for each connection and its address. The client asks ``check`` before every request that carries something
of theirs; the window asks ``must_ask`` before a message is sent, so that in practice the question comes first.
"""
from __future__ import annotations

import hashlib

from core import app_settings, policy
from core.inference.connections import InferenceConnection
from core.inference.errors import Failure, RequestFailed
from core.inference.locality import Locality, classify, host_of, known
from core.inference.token_command import given_by_administrator


def _fingerprint(connection: InferenceConnection) -> str:
    return hashlib.sha256(connection.base_url.encode()).hexdigest()


def _agreed_place(connection: InferenceConnection) -> str | None:
    """Where the server was when the user agreed to this address; None when they didn't."""
    saved = app_settings.get_inference_consents().get(connection.id)
    if not isinstance(saved, dict) or saved.get("address") != _fingerprint(connection):
        return None
    return Locality.PRIVATE.value if saved.get("place") == Locality.PRIVATE.value else Locality.INTERNET.value


def agree(connection: InferenceConnection, place: Locality) -> None:
    """Keep the user's yes. A place that isn't known counts as the internet."""
    where = place if place is Locality.PRIVATE else Locality.INTERNET
    app_settings.set_inference_consents({
        **app_settings.get_inference_consents(), connection.id: {"address": _fingerprint(connection), "place": where.value},
    })


def given_by_organisation(connection: InferenceConnection) -> bool:
    """The organisation agreed for its people (CD13). It counts for this address, wherever that is, and as long as the policy says so."""
    given = policy.managed(connection.id)
    return bool(given and given.consent_given and policy.current().trusted and given.connection.base_url == connection.base_url)


def what_was_not_asked(connection: InferenceConnection) -> str:
    """What the organisation decided for the user, for the chat (CD74). Empty when Qube asked, or had nothing to ask."""
    who = policy.organisation(first=True)
    host = host_of(connection.base_url)
    if given_by_organisation(connection) and not connection.on_this_computer and known(host) is not Locality.THIS_COMPUTER:
        where = f"{host}, {connection.place_given}" if connection.place_given else host
        text = (f"Qube sends your messages, and what a reply needs, to {connection.label} ({where}). {who} has approved this server, "
                "so Qube didn't ask you first.")
        return f"{text} To sign in, Qube runs a command that {policy.organisation()} set up." if given_by_administrator(connection) else text
    if given_by_administrator(connection):
        return f"To sign in to {connection.label}, Qube runs a command that {policy.organisation()} set up, so Qube didn't ask you first."
    return ""


def must_ask(connection: InferenceConnection) -> bool:
    """Whether the user has to be asked, as far as that is known without looking a name up: the UI thread may call this."""
    host, place = host_of(connection.base_url), _agreed_place(connection)
    if connection.on_this_computer or not host or known(host) is Locality.THIS_COMPUTER or given_by_organisation(connection):
        return False
    return place is None or (place == Locality.PRIVATE.value and known(host) is Locality.INTERNET)


def check(connection: InferenceConnection) -> None:
    """Raise unless something of the user's may go to this server. It may look up a name: never on the UI thread."""
    if connection.on_this_computer or given_by_organisation(connection):
        return
    agreed = _agreed_place(connection)
    if agreed == Locality.INTERNET.value:
        return
    place = classify(host_of(connection.base_url), fresh=True)  # a name can lead elsewhere since
    if place is Locality.THIS_COMPUTER or (agreed and place is not Locality.INTERNET):
        return
    moved = "It is on the internet now, no longer on your private network. " if agreed else ""
    raise RequestFailed(Failure("NotAgreed", f"Nothing was sent to {connection.label}. {moved}Send your message again, and Qube asks "
                                             "whether it may use this server."))
